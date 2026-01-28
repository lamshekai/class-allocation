import io
import random
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st


CLASS_COUNTS = {
    1: 7,
    2: 7,
    3: 7,
    4: 6,
    5: 6,
    6: 5,
}

CLASS_LETTERS = ["A", "B", "C", "D", "E", "F", "G"]


def parse_last_grade(last_year_class: str) -> str:
    if not isinstance(last_year_class, str):
        return ""
    last_year_class = last_year_class.strip().upper()
    if last_year_class.startswith("K"):
        return "K3"
    if last_year_class and last_year_class[0].isdigit():
        return f"P{last_year_class[0]}"
    return ""


def target_grade(row: pd.Series) -> str:
    last_grade = parse_last_grade(row["Last_Year_Class"])
    if last_grade == "K3":
        return "P1"
    if not last_grade.startswith("P"):
        return ""
    grade_num = int(last_grade[1:])
    if row.get("Remarks", "").strip().lower() == "retained":
        return last_grade
    return f"P{grade_num + 1}"


def build_class_mapping(num_classes: int, seed: int) -> Dict[int, str]:
    letters = CLASS_LETTERS[:num_classes]
    rng = random.Random(seed)
    rng.shuffle(letters)
    return {idx + 1: letters[idx] for idx in range(num_classes)}


def assign_sequential(df: pd.DataFrame, num_classes: int) -> pd.DataFrame:
    df = df.sort_values("Class_Rank").reset_index(drop=True)
    allocation_ids = [(idx % num_classes) + 1 for idx in range(len(df))]
    df = df.assign(Allocation_ID=allocation_ids)
    return df


def assign_modified_snake(df: pd.DataFrame, num_classes: int) -> pd.DataFrame:
    df = df.sort_values("Form_Rank").reset_index(drop=True)
    allocation_ids: List[int] = []
    for idx in range(len(df)):
        if idx < 14:
            allocation_ids.append((idx % num_classes) + 1)
            continue
        snake_idx = idx - 14
        cycle = num_classes * 2 - 2
        pos = snake_idx % cycle
        if pos < num_classes:
            allocation_ids.append(pos + 1)
        else:
            allocation_ids.append(num_classes - (pos - num_classes) - 1)
    df = df.assign(Allocation_ID=allocation_ids)
    return df


def balance_gender(df: pd.DataFrame, num_classes: int, min_rank: int, max_rank: int) -> pd.DataFrame:
    eligible = df[(df["Form_Rank"].between(min_rank, max_rank))].copy()
    if eligible.empty:
        return df
    for _ in range(200):
        counts = df.groupby(["Allocation_ID", "Gender"]).size().unstack(fill_value=0)
        counts = counts.reindex(range(1, num_classes + 1), fill_value=0)
        counts["diff"] = counts.get("M", 0) - counts.get("F", 0)
        max_class = counts["diff"].idxmax()
        min_class = counts["diff"].idxmin()
        if counts.loc[max_class, "diff"] <= 1 and counts.loc[min_class, "diff"] >= -1:
            break
        swap_from = eligible[(eligible["Allocation_ID"] == max_class) & (eligible["Gender"] == "M")]
        swap_to = eligible[(eligible["Allocation_ID"] == min_class) & (eligible["Gender"] == "F")]
        if swap_from.empty or swap_to.empty:
            break
        from_idx = swap_from.index[0]
        to_idx = swap_to.index[0]
        df.loc[from_idx, "Allocation_ID"], df.loc[to_idx, "Allocation_ID"] = (
            df.loc[to_idx, "Allocation_ID"],
            df.loc[from_idx, "Allocation_ID"],
        )
    return df


def balance_discipline(df: pd.DataFrame, num_classes: int, min_rank: int, max_rank: int) -> pd.DataFrame:
    eligible = df[(df["Form_Rank"].between(min_rank, max_rank))].copy()
    if eligible.empty:
        return df
    for _ in range(200):
        d_counts = df[df["Discipline"].eq("D")].groupby("Allocation_ID").size()
        d_counts = d_counts.reindex(range(1, num_classes + 1), fill_value=0)
        max_class = d_counts.idxmax()
        min_class = d_counts.idxmin()
        if d_counts[max_class] - d_counts[min_class] <= 1:
            break
        swap_from = eligible[(eligible["Allocation_ID"] == max_class) & (eligible["Discipline"] == "D")]
        swap_to = eligible[(eligible["Allocation_ID"] == min_class) & (eligible["Discipline"] != "D")]
        if swap_from.empty or swap_to.empty:
            break
        from_idx = swap_from.index[0]
        to_idx = swap_to.index[0]
        df.loc[from_idx, "Allocation_ID"], df.loc[to_idx, "Allocation_ID"] = (
            df.loc[to_idx, "Allocation_ID"],
            df.loc[from_idx, "Allocation_ID"],
        )
    return df


def adjust_retained(df: pd.DataFrame, mapping: Dict[int, str]) -> pd.DataFrame:
    retained = df[df["Remarks"].str.lower().eq("retained")].copy()
    if retained.empty:
        return df
    for idx, row in retained.iterrows():
        old_letter = str(row["Last_Year_Class"])[-1:].upper()
        new_letter = mapping.get(int(row["Allocation_ID"]), "")
        if old_letter != new_letter:
            continue
        candidates = df[(df["Remarks"].str.lower() != "retained") & (df["Allocation_ID"] != row["Allocation_ID"])].copy()
        if candidates.empty:
            continue
        candidate = candidates.iloc[0]
        df.loc[idx, "Allocation_ID"], df.loc[candidate.name, "Allocation_ID"] = (
            df.loc[candidate.name, "Allocation_ID"],
            df.loc[idx, "Allocation_ID"],
        )
    return df


def build_summary(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = (
        df.groupby("New_Class")
        .agg(Total=("New_Class", "size"),
             Boys=("Gender", lambda x: (x == "M").sum()),
             Girls=("Gender", lambda x: (x == "F").sum()))
        .reset_index()
        .sort_values("New_Class")
    )
    discipline = df[df["Discipline"].eq("D")].groupby("New_Class").apply(
        lambda x: ", ".join(x["Eng_Name"].astype(str))
    ).reset_index(name="Discipline_D_Students")
    retained = df[df["Remarks"].str.lower().eq("retained")][
        ["Eng_Name", "Last_Year_Class", "New_Class"]
    ].reset_index(drop=True)
    return counts, discipline, retained


def export_excel(df: pd.DataFrame, summary_tables: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> bytes:
    output = io.BytesIO()
    counts, discipline, retained = summary_tables
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Allocations")
        counts.to_excel(writer, index=False, sheet_name="Summary")
        discipline.to_excel(writer, index=False, sheet_name="Summary", startrow=len(counts) + 2)
        retained.to_excel(writer, index=False, sheet_name="Summary", startrow=len(counts) + len(discipline) + 4)
    output.seek(0)
    return output.read()


st.set_page_config(page_title="Class Allocation", layout="wide")

st.title("Primary School Class Allocation")

uploaded_file = st.file_uploader("Upload Excel file", type=["xlsx"])
seed = st.number_input("Random seed for class letter mapping", value=42, step=1)

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    st.subheader("Preview")
    st.dataframe(df.head(20))

    df["Target_Grade"] = df.apply(target_grade, axis=1)

    st.subheader("Phase 3 Settings (P5 → P6)")
    p5_classes = [f"5{letter}" for letter in CLASS_LETTERS[:6]]
    split_class = st.selectbox("Which P5 class will be split?", p5_classes)

    remaining_classes = [cls for cls in p5_classes if cls != split_class]
    p6_classes = [f"6{letter}" for letter in CLASS_LETTERS[:5]]

    mapping: Dict[str, str] = {}
    available_p6 = p6_classes.copy()
    for cls in remaining_classes:
        choice = st.selectbox(f"Map {cls} to P6 class", options=available_p6, key=f"map_{cls}")
        mapping[cls] = choice
        if choice in available_p6:
            available_p6.remove(choice)

    if st.button("Run Allocation"):
        results = []
        for grade, num_classes in CLASS_COUNTS.items():
            target = f"P{grade}"
            group = df[df["Target_Grade"] == target].copy()
            if group.empty:
                continue
            if grade == 1:
                group = assign_sequential(group, num_classes)
                group = balance_gender(group, num_classes, 1, group["Class_Rank"].max())
            elif grade in {2, 3, 4, 5}:
                group = assign_modified_snake(group, num_classes)
                group = balance_discipline(group, num_classes, 130, 180)
                group = balance_gender(group, num_classes, 130, 180)
            elif grade == 6:
                intact = group[group["Last_Year_Class"].isin(mapping.keys())].copy()
                split = group[group["Last_Year_Class"].eq(split_class)].copy()
                intact["Allocation_ID"] = intact["Last_Year_Class"].map(
                    {cls: idx + 1 for idx, cls in enumerate(mapping.keys())}
                )
                split = assign_sequential(split, num_classes)
                split = balance_gender(split, num_classes, 1, split["Form_Rank"].max())
                group = pd.concat([intact, split], ignore_index=True)
            mapping_letters = build_class_mapping(num_classes, seed + grade)
            group = adjust_retained(group, mapping_letters)
            group["New_Class"] = group["Allocation_ID"].map(mapping_letters).map(
                lambda letter: f"{grade}{letter}"
            )
            results.append(group)

        if results:
            final_df = pd.concat(results).sort_index()
            summary = build_summary(final_df)
            st.subheader("Allocation Summary")
            st.dataframe(summary[0])
            st.dataframe(summary[1])
            st.dataframe(summary[2])

            excel_bytes = export_excel(final_df, summary)
            st.download_button(
                label="Download Allocations",
                data=excel_bytes,
                file_name="class_allocation.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        else:
            st.warning("No matching records found for allocation.")
