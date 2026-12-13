import os, re, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

BASE = os.environ.get("SNU_CTL_BASE", ".")
PROC = os.path.join(BASE, "02_Processed_Datasets")
P2_DIR = os.path.join(BASE, "06_Paper2_Attrition_UrbanRural_INLA")
os.makedirs(os.path.join(P2_DIR, "00_설계"), exist_ok=True)
os.makedirs(os.path.join(P2_DIR, "01_결과표"), exist_ok=True)
os.makedirs(os.path.join(P2_DIR, "02_그림"), exist_ok=True)

SIDO_MAP = {
    "서울특별시": "서울", "서울시": "서울", "서울": "서울",
    "부산광역시": "부산", "부산시": "부산", "부산": "부산",
    "대구광역시": "대구", "대구시": "대구", "대구": "대구",
    "인천광역시": "인천", "인천시": "인천", "인천": "인천",
    "광주광역시": "광주", "광주시": "광주", "광주": "광주",
    "대전광역시": "대전", "대전시": "대전", "대전": "대전",
    "울산광역시": "울산", "울산시": "울산", "울산": "울산",
    "세종특별자치시": "세종", "세종시": "세종", "세종": "세종",
    "경기도": "경기", "경기": "경기",
    "강원특별자치도": "강원", "강원도": "강원", "강원": "강원",
    "충청북도": "충북", "충북": "충북",
    "충청남도": "충남", "충남": "충남",
    "전북특별자치도": "전북", "전라북도": "전북", "전북": "전북",
    "전라남도": "전남", "전남": "전남",
    "경상북도": "경북", "경북": "경북",
    "경상남도": "경남", "경남": "경남",
    "제주특별자치도": "제주", "제주도": "제주", "제주": "제주",
}

m29 = pd.read_csv(os.path.join(PROC, "12_SNU_CTL_29지표_전국대학_11년슈퍼마스터_2015_2025.csv"))
sup = pd.read_csv(os.path.join(PROC, "13_SUPER_MASTER_전국229시군구_교육학습사회경제_2011_2025.csv"))

# Attach exact Urban-Rural (ur2: Urban vs Rural; ur3: Metro_Gu / City_Si / Rural_Gun) + district youth migration & wage!
sup_sgg = sup.groupby(["sido", "sigungu", "year"], as_index=False).agg(
    ur2=("ur2", "first"), ur3=("ur3", "first"),
    local_wage_mkrw=("wage_res_avg_mkrw", "mean"),
    local_youth_netmig=("youth_netmig_rate", "mean"),
    local_fiscal_aut=("fiscal_autonomy", "mean"),
    local_ba_plus=("adult_ba_plus_pct_2025", "mean"),
)
# Also static ur2/ur3 fallback for any district-year missing dynamic
sup_static = sup.groupby(["sido", "sigungu"], as_index=False).agg(ur2_s=("ur2", "first"), ur3_s=("ur3", "first"))

m29["sido_clean"] = m29["sido"].map(SIDO_MAP).fillna(m29["sido"])
df = m29.merge(sup_sgg, left_on=["sido_clean", "sigungu", "year"], right_on=["sido", "sigungu", "year"], how="left", suffixes=("", "_sup"))
df = df.merge(sup_static, left_on=["sido_clean", "sigungu"], right_on=["sido", "sigungu"], how="left", suffixes=("", "_st"))
df["ur2"] = df["ur2"].fillna(df["ur2_s"])
df["ur3"] = df["ur3"].fillna(df["ur3_s"])
df["univ_key"] = df["school"].astype(str).str.replace(r"\s+", "", regex=True)
df["capital"] = df["sido_clean"].isin(["서울", "인천", "경기"]).astype(int)
df["private"] = df["founding"].astype(str).str.contains("사립", na=False).astype(int)
df["rural"] = (df["ur2"] == "Rural").astype(int)
df["noncap"] = 1 - df["capital"]
df["log_exp"] = np.log1p(df["per_student_exp_mkrw"].clip(lower=0))
df["log_enrolled"] = np.log1p(df["enrolled_n"].clip(lower=0))
df["log_schol"] = np.log1p(df["scholarship_per_student_mkrw"].clip(lower=0))

# Compute voluntary withdrawal share cleanly if not present
if "voluntary_share_pct" not in df.columns:
    c_w = [c for c in df.columns if "withdraw" in c.lower() or "자퇴" in c]
    if c_w and "dropout_n" in df.columns:
        df["voluntary_share_pct"] = 100.0 * df[c_w[0]] / df["dropout_n"].replace(0, np.nan)
if "dropout_rate_pct" not in df.columns and "dropout_rate" in df.columns:
    df["dropout_rate_pct"] = df["dropout_rate"]

# 1. Descriptive Urban-Rural 3-Tier & Capital/Non-Capital Gradient Table (2015-2025)
desc_rows = []
for grp_col, grp_name in [("ur3", "Urban-Rural 3-Tier"), ("ur2", "Urban-Rural 2-Tier"), ("capital", "Capital Region")]:
    for val, g in df.dropna(subset=["dropout_rate_pct", "voluntary_share_pct"]).groupby(grp_col):
        desc_rows.append({
            "stratification": grp_name, "group": str(val),
            "n_univ_yrs": len(g), "n_univ": g["univ_key"].nunique(),
            "dropout_mean": round(g["dropout_rate_pct"].mean(), 2),
            "dropout_med": round(g["dropout_rate_pct"].median(), 2),
            "voluntary_share_mean": round(g["voluntary_share_pct"].mean(), 2),
            "voluntary_share_med": round(g["voluntary_share_pct"].median(), 2),
            "ft_teach_mean": round(g["fulltime_teaching_pct"].mean(), 2),
            "small_le20_mean": round(g["small_le20_pct"].mean(), 2),
            "per_stu_exp_med": round(g["per_student_exp_mkrw"].median(), 2),
            "dorm_cap_med": round(g["dorm_capacity_rate_pct"].median(), 2),
            "elite_hs_med": round(g["fresh_elite_hs_pct"].median(), 2),
        })
desc_df = pd.DataFrame(desc_rows)
desc_df.to_csv(os.path.join(P2_DIR, "01_결과표", "Table1_P2_UrbanRural_TwoRegimes_Gradient.csv"), index=False, encoding="utf-8-sig")
print("=== Paper 2 Table 1: Two Regimes of Attrition across Urban-Rural Gradient ===")
print(desc_df.to_string(index=False))

# 2. Pre-specified 29-Indicator Determinants + SciRep Norovirus Urban-Rural Stratified & Interaction Models!
CONT_VARS = [
    "log_enrolled",
    "fresh_elite_hs_pct",
    "log_exp",
    "log_schol",
    "dorm_capacity_rate_pct",
    "fulltime_teaching_pct",
    "small_le20_pct",
    "student_faculty_ratio",
    "local_youth_netmig",
]
p2 = df.dropna(subset=["dropout_rate_pct", "voluntary_share_pct", "ur2", "ur3"] + CONT_VARS).copy()
for c in CONT_VARS:
    p2[f"z_{c}"] = (p2[c] - p2[c].mean()) / p2[c].std()

x_cols_total = ["rural", "capital", "private"] + [f"z_{c}" for c in CONT_VARS]
X_vif = sm.add_constant(p2[x_cols_total])
vif_rows = [{"variable": col, "vif": round(float(variance_inflation_factor(X_vif.values, i + 1)), 3)} for i, col in enumerate(x_cols_total)]
vif_df = pd.DataFrame(vif_rows)
vif_df["pass_le10"] = vif_df["vif"] <= 10.0
vif_df.to_csv(os.path.join(P2_DIR, "00_설계", "G01_VIF_Audit_P2.csv"), index=False, encoding="utf-8-sig")
print(f"\n=== Paper 2 Strict VIF <= 10 Gate (N={len(p2)}, {p2['univ_key'].nunique()} univs, Max VIF={vif_df['vif'].max():.2f}) ===")
print(vif_df.to_string(index=False))
assert vif_df["pass_le10"].all(), "VIF > 10!"

# Fit SciRep Norovirus Style Stratified Models: Total / Metro_Gu / City_Si / Rural_Gun + Non-Capital vs Capital!
all_res = []
for dep, dep_label in [("dropout_rate_pct", "Overall_Dropout_Rate"), ("voluntary_share_pct", "Voluntary_Withdrawal_Share")]:
    # Total pooled model
    rhs_tot = " + ".join(x_cols_total) + " + C(year)"
    m_tot = smf.ols(f"{dep} ~ {rhs_tot}", data=p2).fit(cov_type="cluster", cov_kwds={"groups": p2["univ_key"]})
    ci = m_tot.conf_int()
    for term in x_cols_total:
        all_res.append({
            "outcome": dep_label, "stratum": "Total_National", "term": term,
            "coef": round(m_tot.params[term], 3), "se": round(m_tot.bse[term], 3),
            "ci_low": round(ci.loc[term, 0], 3), "ci_high": round(ci.loc[term, 1], 3),
            "p_val": round(m_tot.pvalues[term], 5), "n_obs": int(m_tot.nobs), "r2": round(m_tot.rsquared, 4)
        })
    # Stratified Urban (Metro_Gu + City_Si) vs Rural (Gun) + Capital vs Non-Capital (SciRep Norovirus Design!)
    x_strat = ["private"] + [f"z_{c}" for c in CONT_VARS]
    rhs_s = " + ".join(x_strat) + " + C(year)"
    for st_name, sub_df in [
        ("Urban_MetroGu_and_CitySi", p2[p2["rural"] == 0]),
        ("Rural_Gun", p2[p2["rural"] == 1]),
        ("Capital_Region", p2[p2["capital"] == 1]),
        ("NonCapital_Region", p2[p2["capital"] == 0]),
    ]:
        if sub_df["univ_key"].nunique() < 15:
            continue
        ms = smf.ols(f"{dep} ~ {rhs_s}", data=sub_df).fit(cov_type="cluster", cov_kwds={"groups": sub_df["univ_key"]})
        ci_s = ms.conf_int()
        for term in x_strat:
            all_res.append({
                "outcome": dep_label, "stratum": st_name, "term": term,
                "coef": round(ms.params[term], 3), "se": round(ms.bse[term], 3),
                "ci_low": round(ci_s.loc[term, 0], 3), "ci_high": round(ci_s.loc[term, 1], 3),
                "p_val": round(ms.pvalues[term], 5), "n_obs": int(ms.nobs), "r2": round(ms.rsquared, 4)
            })

res_df = pd.DataFrame(all_res)
res_df.to_csv(os.path.join(P2_DIR, "01_결과표", "Table2_P2_SciRep_UrbanRural_Stratified_Models.csv"), index=False, encoding="utf-8-sig")

# Formal Interaction Test: Rural x (Instructional Ecology & Resources) — SciRep Noro / B. cereus standard!
inter_rows = []
for dep, dep_label in [("dropout_rate_pct", "Overall_Dropout_Rate"), ("voluntary_share_pct", "Voluntary_Withdrawal_Share")]:
    for key_var in ["z_fulltime_teaching_pct", "z_small_le20_pct", "z_log_exp", "z_dorm_capacity_rate_pct", "z_fresh_elite_hs_pct"]:
        rhs_i = " + ".join(x_cols_total) + f" + rural:{key_var} + C(year)"
        mi = smf.ols(f"{dep} ~ {rhs_i}", data=p2).fit(cov_type="cluster", cov_kwds={"groups": p2["univ_key"]})
        iterm = f"rural:{key_var}"
        ci_i = mi.conf_int()
        inter_rows.append({
            "outcome": dep_label, "interaction": iterm,
            "coef": round(mi.params[iterm], 3), "se": round(mi.bse[iterm], 3),
            "ci_low": round(ci_i.loc[iterm, 0], 3), "ci_high": round(ci_i.loc[iterm, 1], 3),
            "p_val": round(mi.pvalues[iterm], 5)
        })
inter_df = pd.DataFrame(inter_rows)
inter_df.to_csv(os.path.join(P2_DIR, "01_결과표", "Table3_P2_Rural_Interactions.csv"), index=False, encoding="utf-8-sig")

print("\n=== Paper 2 Total National Models (Dropout vs Voluntary Withdrawal) ===")
print(res_df[res_df["stratum"] == "Total_National"].to_string(index=False))
print("\n=== Paper 2 Formal Rural x Instructional-Ecology Interactions ===")
print(inter_df.to_string(index=False))
