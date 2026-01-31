# app_osnaca_comparator.py
# OSNACA Reference Comparator + Pathfinder Tab
#
# Key features:
# - Robust header standardization + unit parsing + alias + fuzzy matching (rapidfuzz)
# - Confidence scoring + conflict resolution + human-in-the-loop confirmation
# - Persistent mapping cache
# - Explicit handling of <LOD values (censoring flags + reliability stats)
# - OSNACA reference mapping uses the SAME resolver (fixes "too few elements in common")
# - Transparent distance-based similarity and PCA
# - Pathfinder tab:
#   1) Pathfinders in uploaded data (target = top decile strongest matches)
#   2) Pathfinders in top 3 matched reference deposits
#   3) Overlap view + missing/heavily censored columns
#   4) Visual-first outputs and auditable sample counts

from __future__ import annotations

import os
import re
import json
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

try:
    from rapidfuzz import fuzz, process  # type: ignore
    HAS_RAPIDFUZZ = True
except Exception:
    HAS_RAPIDFUZZ = False

try:
    import yaml  # type: ignore
    HAS_YAML = True
except Exception:
    HAS_YAML = False


# =============================
# CONFIG
# =============================
DEFAULT_BASE_DIR = r"C:\Users\Zeed\Desktop\OSNACA REF COMPARATOR"
DEFAULT_OSNACA_DATA = "OSNACA-Data-1.xlsx"
DEFAULT_OSNACA_META = "OSNACA-Metadata-1.xlsx"
DEFAULT_ACA_CSV = "Rudnick_Gao_2003_UCC_ACA_ppm.csv"

DEFAULT_CACHE_FILE = "known_mappings_cache.json"

AUTO_ACCEPT_THRESHOLD = 90
REVIEW_THRESHOLD_LOW = 70

CANON_UNITS = ["ppm", "ppb", "pct", "wtpct", "gpt", "unknown"]

# Censoring defaults
LOD_SUBSTITUTE = "half"  # "half" -> replace <LOD with 0.5*LOD ; "lod" -> LOD ; "zero" -> 0


# =============================
# Aliases (extendable)
# =============================
DEFAULT_ELEMENT_ALIASES: Dict[str, List[str]] = {
    "Au": ["au", "gold"],
    "Ag": ["ag", "silver"],
    "Cu": ["cu", "copper"],
    "Pb": ["pb", "lead"],
    "Zn": ["zn", "zinc"],
    "Ni": ["ni", "nickel"],
    "Co": ["co", "cobalt"],
    "As": ["as", "arsenic"],
    "Sb": ["sb", "antimony"],
    "Mo": ["mo", "molybdenum"],
    "W":  ["w", "tungsten", "wolfram"],
    "Sn": ["sn", "tin"],
    "Fe": ["fe", "iron"],
    "Mn": ["mn", "manganese"],
    "Cr": ["cr", "chromium"],
    "Ti": ["ti", "titanium"],
    "Al": ["al", "aluminium", "aluminum"],
    "Si": ["si", "silicon", "silica"],
    "Mg": ["mg", "magnesium"],
    "Ca": ["ca", "calcium"],
    "Na": ["na", "sodium"],
    "K":  ["k", "potassium"],
    "S":  ["s", "sulfur", "sulphur"],
}

NON_ELEMENT_TOKENS = {
    "sample", "sampleid", "sample_id", "id", "hole", "dhid", "depth", "from", "to",
    "east", "north", "easting", "northing", "rl", "x", "y", "z", "latitude", "longitude",
    "lith", "lithology", "comment", "notes", "lab", "method", "batch", "project"
}
AMBIGUOUS_SHORT = {"s", "si"}


# =============================
# File I/O
# =============================
def safe_read_excel(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_excel(path)

def safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)

def looks_like_bad_header(columns: List[object]) -> bool:
    cols = [str(c) for c in columns]
    if len(cols) == 0:
        return True
    unnamed = sum(1 for c in cols if "unnamed" in c.lower())
    numericish = sum(1 for c in cols if re.fullmatch(r"-?\d+(\.\d+)?", c.strip()) is not None)
    return (unnamed + numericish) / max(1, len(cols)) >= 0.35

def read_uploaded_table(uploaded_file, header_mode: str = "auto") -> pd.DataFrame:
    name = uploaded_file.name.lower()

    def _read(header):
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file, header=header)
        if name.endswith(".xlsx") or name.endswith(".xls"):
            return pd.read_excel(uploaded_file, header=header)
        raise ValueError("Please upload a CSV or Excel file (.csv, .xlsx, .xls).")

    if header_mode == "header":
        return _read(0)

    if header_mode == "noheader":
        df0 = _read(None)
        df0.columns = [f"col_{i+1}" for i in range(df0.shape[1])]
        return df0

    df = _read(0)
    if looks_like_bad_header(list(df.columns)):
        uploaded_file.seek(0)
        df2 = _read(None)
        df2.columns = [f"col_{i+1}" for i in range(df2.shape[1])]
        return df2
    return df


# =============================
# Header standardisation + unit parsing
# =============================
UNIT_PATTERNS = [
    (r"\bppb\b", "ppb"),
    (r"\bppm\b", "ppm"),
    (r"\bg\/t\b|\bgpt\b|\bg_t\b", "gpt"),
    (r"\bwt%?\b|\bwtpct\b|\bpercent\b|\b%\b|\bpct\b", "pct"),
]

def normalize_unicode(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = s.replace("µ", "u").replace("μ", "u")
    return s

def standardize_header(raw: str) -> Dict[str, object]:
    raw_s = "" if raw is None else str(raw)
    s = raw_s.strip()
    s = normalize_unicode(s)
    lower = s.lower()

    unit = "unknown"
    for pat, u in UNIT_PATTERNS:
        if re.search(pat, lower):
            unit = u
            break

    cleaned = lower
    cleaned = re.sub(r"[\(\)\[\]\{\}]", " ", cleaned)
    cleaned = re.sub(r"[,:;\"'`]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    tokens = re.split(r"[\s_\-\/]+", cleaned)
    tokens = [t for t in tokens if t]
    tokens_wo_units = [t for t in tokens if t not in {"ppm", "ppb", "pct", "wt%", "wtpct", "gpt", "g/t", "%"}]

    name = tokens_wo_units[0] if tokens_wo_units else ""
    return {"raw": raw_s, "cleaned": cleaned, "name": name, "unit": unit, "tokens": tokens_wo_units}


# =============================
# ACA lookup
# =============================
def clean_colname(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace("_", "").replace("-", "")
    return s.lower()

def build_aca_lookup(aca_df: pd.DataFrame) -> Dict[str, float]:
    cols = {clean_colname(c): c for c in aca_df.columns}

    element_col = cols.get("element") or cols.get("elem") or cols.get("el") or aca_df.columns[0]
    ppm_col = None
    for k in ["ppm", "uccppm", "aca", "value", "abundanceppm"]:
        if k in cols:
            ppm_col = cols[k]
            break
    if ppm_col is None:
        ppm_col = aca_df.columns[1] if len(aca_df.columns) > 1 else aca_df.columns[0]

    tmp = aca_df[[element_col, ppm_col]].copy()
    tmp[element_col] = tmp[element_col].astype(str).str.strip()
    tmp[ppm_col] = pd.to_numeric(tmp[ppm_col], errors="coerce")
    tmp = tmp.dropna(subset=[ppm_col])

    lookup: Dict[str, float] = {}
    for el, v in zip(tmp[element_col], tmp[ppm_col]):
        if not el:
            continue
        el = str(el).strip()
        if not el:
            continue
        lookup[el] = float(v)
        lookup[el.upper()] = float(v)
        lookup[el.capitalize()] = float(v)
    return lookup

def list_aca_elements(aca_lookup: Dict[str, float]) -> List[str]:
    els = set()
    for k in aca_lookup.keys():
        if k and 1 <= len(k) <= 3 and k.isalpha():
            els.add(k.capitalize())
    return sorted(els)


# =============================
# Unit conversion to ppm
# =============================
def unit_to_ppm_factor(unit: str) -> float:
    u = (unit or "").lower().strip()
    if u == "ppm":
        return 1.0
    if u == "ppb":
        return 1.0 / 1000.0
    if u in ("pct", "wtpct"):
        return 10000.0
    if u == "gpt":
        return 1.0
    return 1.0


# =============================
# <LOD parsing (explicit censor handling)
# =============================
_LOD_RE = re.compile(r"^\s*<\s*([0-9]*\.?[0-9]+)\s*$")

def parse_series_with_lod(s: pd.Series, substitute: str = LOD_SUBSTITUTE) -> Tuple[pd.Series, pd.Series]:
    """
    Returns:
      numeric_series (float)
      censored_mask (bool) True where original value was "<LOD"
    Rules:
      "<0.5" -> LOD=0.5 -> substitute:
         half -> 0.25, lod -> 0.5, zero -> 0.0
    Non-numeric strings -> NaN
    """
    censored = pd.Series(False, index=s.index)

    # Convert to string safely
    ss = s.astype(str)

    out = pd.to_numeric(s, errors="coerce")

    # detect <LOD patterns
    m = ss.str.match(_LOD_RE)
    if m.any():
        lod_vals = ss[m].str.extract(_LOD_RE)[0]
        lod_vals = pd.to_numeric(lod_vals, errors="coerce")
        censored.loc[m] = True

        if substitute == "half":
            repl = 0.5 * lod_vals
        elif substitute == "lod":
            repl = lod_vals
        elif substitute == "zero":
            repl = 0.0
        else:
            repl = 0.5 * lod_vals

        out.loc[m] = repl.values

    return out.astype(float), censored.astype(bool)


# =============================
# Mapping cache
# =============================
def cache_path(base_dir: str) -> str:
    return os.path.join(base_dir, DEFAULT_CACHE_FILE)

def load_mapping_cache(base_dir: str) -> Dict[str, Dict[str, str]]:
    p = cache_path(base_dir)
    if not os.path.exists(p):
        return {"aliases": {}, "units": {}}
    try:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            return {"aliases": {}, "units": {}}
        obj.setdefault("aliases", {})
        obj.setdefault("units", {})
        return obj
    except Exception:
        return {"aliases": {}, "units": {}}

def save_mapping_cache(base_dir: str, obj: Dict[str, Dict[str, str]]) -> None:
    p = cache_path(base_dir)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# =============================
# Candidate matching + scoring
# =============================
@dataclass
class MappingCandidate:
    source_column: str
    std_name: str
    tokens: List[str]
    detected_unit: str
    proposed_element: str
    confidence: int
    reason: str
    status: str  # auto/review/reject


def build_alias_reverse_map(aliases: Dict[str, List[str]]) -> Dict[str, str]:
    rev: Dict[str, str] = {}
    for canon, terms in aliases.items():
        for t in terms:
            rev[t.lower()] = canon
    return rev

def fuzzy_best_match(query: str, choices: List[str]) -> Tuple[Optional[str], int]:
    if not HAS_RAPIDFUZZ:
        return None, 0
    if not query:
        return None, 0
    match = process.extractOne(query, choices, scorer=fuzz.WRatio)
    if not match:
        return None, 0
    return match[0], int(match[1])

def score_mapping(std: Dict[str, object], aca_elements: List[str], alias_rev: Dict[str, str]) -> Tuple[str, int, str]:
    name = str(std.get("name", "")).lower()
    tokens = [t.lower() for t in (std.get("tokens", []) or [])]

    non_element_hits = sum(1 for t in tokens if t in NON_ELEMENT_TOKENS)
    base_penalty = 10 * non_element_hits

    # exact canonical match
    for e in aca_elements:
        if name == e.lower():
            score = 100 - base_penalty
            if name in AMBIGUOUS_SHORT:
                score -= 20
            return e, max(0, score), "exact"

    # alias
    if name in alias_rev:
        e = alias_rev[name]
        score = 95 - base_penalty
        if name in AMBIGUOUS_SHORT:
            score -= 20
        return e, max(0, score), "alias"

    # token alias
    for t in tokens:
        if t in alias_rev:
            e = alias_rev[t]
            score = 88 - base_penalty
            if t in AMBIGUOUS_SHORT:
                score -= 20
            return e, max(0, score), "token-alias"

    # fuzzy
    choices = list(alias_rev.keys()) + [e.lower() for e in aca_elements]
    best, fscore = fuzzy_best_match(name, choices)
    if best and fscore > 0:
        if best in alias_rev:
            e = alias_rev[best]
            score = min(90, fscore) - base_penalty
            if best in AMBIGUOUS_SHORT:
                score -= 20
            return e, max(0, score), f"fuzzy({best})"

    return "", 0, "no-match"

def propose_mappings(
    df: pd.DataFrame,
    aca_lookup: Dict[str, float],
    base_dir: str,
    aliases: Dict[str, List[str]],
    use_cache: bool = True,
) -> pd.DataFrame:
    aca_elements = list_aca_elements(aca_lookup)
    alias_rev = build_alias_reverse_map(aliases)

    cache_obj = load_mapping_cache(base_dir) if use_cache else {"aliases": {}, "units": {}}
    cache_aliases = cache_obj.get("aliases", {})
    cache_units = cache_obj.get("units", {})

    rows: List[MappingCandidate] = []

    for col in df.columns:
        raw = str(col)
        std = standardize_header(raw)

        cached_el = cache_aliases.get(raw, "")
        cached_unit = cache_units.get(raw, "")

        detected_unit = cached_unit if cached_unit else str(std["unit"])

        if cached_el:
            proposed = cached_el
            confidence = 100
            reason = "cache"
        else:
            proposed, confidence, reason = score_mapping(std, aca_elements, alias_rev)

        if proposed and confidence >= AUTO_ACCEPT_THRESHOLD:
            status = "auto"
        elif proposed and REVIEW_THRESHOLD_LOW <= confidence < AUTO_ACCEPT_THRESHOLD:
            status = "review"
        else:
            status = "reject"

        rows.append(
            MappingCandidate(
                source_column=raw,
                std_name=str(std["name"]),
                tokens=list(std["tokens"]),
                detected_unit=detected_unit,
                proposed_element=proposed,
                confidence=int(confidence),
                reason=reason,
                status=status,
            )
        )

    out = pd.DataFrame([r.__dict__ for r in rows])
    return out


# =============================
# Conflicts + apply mapping
# =============================
def resolve_conflicts(mapping_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    warnings = []
    df = mapping_df.copy()
    df["final_element"] = df["final_element"].fillna("").astype(str).str.strip()

    for el, sub in df[df["final_element"] != ""].groupby("final_element"):
        if len(sub) <= 1:
            continue
        sub_sorted = sub.sort_values(["final_confidence"], ascending=False)
        keep_idx = sub_sorted.index[0]
        drop_idx = [i for i in sub_sorted.index if i != keep_idx]
        df.loc[drop_idx, "final_status"] = "conflict"
        warnings.append(f"Conflict: multiple columns mapped to {el}. Kept '{df.loc[keep_idx, 'source_column']}', flagged others.")
    return df, warnings

def apply_confirmed_mapping(
    df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    lod_substitute: str = LOD_SUBSTITUTE
) -> Tuple[pd.DataFrame, List[str], pd.DataFrame, List[str]]:
    """
    Returns:
      df_ppm (mapped cols renamed to canonical elements and converted to ppm)
      element_cols (canonical element names)
      reliability_df columns: element, n, missing_frac, censored_frac
      warnings
    """
    warnings = []
    out = df.copy()

    m = mapping_df.copy()
    m["final_element"] = m["final_element"].fillna("").astype(str).str.strip()
    m["final_unit"] = m["final_unit"].fillna("unknown").astype(str).str.strip().str.lower()
    m["final_status"] = m["final_status"].fillna("").astype(str)

    m = m[m["final_element"] != ""]
    if m.empty:
        return out, [], pd.DataFrame(columns=["element", "n", "missing_frac", "censored_frac"]), ["No mapped element columns were confirmed."]

    rename_map = {}
    reli_rows = []

    for _, r in m.iterrows():
        src = r["source_column"]
        el = r["final_element"].strip().capitalize()
        unit = r["final_unit"]

        # parse numeric + <LOD censoring explicitly
        numeric, cens_mask = parse_series_with_lod(out[src], substitute=lod_substitute)

        # unit conversion
        factor = unit_to_ppm_factor(unit)
        if unit == "unknown":
            warnings.append(f"Unit unknown for '{src}' → {el}. Assuming values are already ppm.")
        numeric_ppm = numeric * factor

        out[src] = numeric_ppm
        rename_map[src] = el

        n = len(numeric_ppm)
        missing_frac = float(pd.isna(numeric_ppm).mean())
        censored_frac = float(cens_mask.mean())
        reli_rows.append({"element": el, "n": n, "missing_frac": missing_frac, "censored_frac": censored_frac})

    out = out.rename(columns=rename_map)
    element_cols = sorted(list(rename_map.values()))
    reliability_df = pd.DataFrame(reli_rows).sort_values("element").reset_index(drop=True)

    return out, element_cols, reliability_df, warnings


# =============================
# Normalisation + similarity
# =============================
def apply_aca_log_ratio(df_ppm: pd.DataFrame, element_cols: List[str], aca_lookup: Dict[str, float], eps: float = 1e-6) -> pd.DataFrame:
    X = df_ppm[element_cols].copy()
    X = X.where(X > 0, np.nan)
    transformed = pd.DataFrame(index=df_ppm.index)
    for c in element_cols:
        base = aca_lookup.get(c, aca_lookup.get(c.upper(), None))
        if base is None or base <= 0:
            transformed[c] = np.nan
        else:
            transformed[c] = np.log10((X[c] / base) + eps)
    return transformed

def align_feature_space(ref_feat: pd.DataFrame, proj_feat: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    common = [c for c in ref_feat.columns if c in proj_feat.columns]
    ref = ref_feat[common].copy()
    proj = proj_feat[common].copy()
    keep = []
    for c in common:
        if not ref[c].isna().all() and not proj[c].isna().all():
            keep.append(c)
    return ref[keep], proj[keep], keep

def impute_with_ref_medians(ref: pd.DataFrame, proj: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    med = ref.median(axis=0, skipna=True)
    return ref.fillna(med), proj.fillna(med)

def normalise_join_values(s: pd.Series) -> pd.Series:
    def fix(v):
        if pd.isna(v):
            return None
        t = str(v).strip()
        if re.fullmatch(r"\d+(\.0+)?", t):
            return str(int(float(t)))
        return t
    return s.apply(fix)


# =============================
# OSNACA metadata join
# =============================
def find_join_key(osnaca_data: pd.DataFrame, osnaca_meta: pd.DataFrame) -> Tuple[str, str]:
    dcols = {clean_colname(c): c for c in osnaca_data.columns}
    mcols = {clean_colname(c): c for c in osnaca_meta.columns}

    data_key = None
    meta_key = None

    for k in ["sample", "sampleno", "id", "osnaca", "osnacanumber"]:
        if k in dcols:
            data_key = dcols[k]
            break
    for k in ["osnacanumber", "osnacano", "sample", "id", "osnaca"]:
        if k in mcols:
            meta_key = mcols[k]
            break

    if data_key is None:
        data_key = osnaca_data.columns[0]
    if meta_key is None:
        meta_key = osnaca_meta.columns[0]

    return data_key, meta_key

def choose_group_label_col(meta: pd.DataFrame) -> str:
    cols = {clean_colname(c): c for c in meta.columns}
    for k in ["depositname", "deposit", "deposit_name"]:
        if k in cols:
            return cols[k]
    for k in ["class", "depositclass", "type"]:
        if k in cols:
            return cols[k]
    for k in ["subclass", "sub_class", "subtype"]:
        if k in cols:
            return cols[k]
    return meta.columns[-1]


# =============================
# Pathfinder stats (robust separation)
# =============================
def robust_separation_stats(
    x_target: pd.Series,
    x_bg: pd.Series
) -> Dict[str, float]:
    """
    Robust separation between target and background.
    Returns:
      - n_target, n_bg
      - med_target, med_bg
      - delta_median
      - mad_pooled
      - robust_z = delta_median / mad_pooled
      - auc (probability superiority) via ranks
    """
    xt = x_target.dropna()
    xb = x_bg.dropna()

    n_t = int(len(xt))
    n_b = int(len(xb))
    if n_t < 5 or n_b < 5:
        return {
            "n_target": n_t, "n_bg": n_b,
            "med_target": np.nan, "med_bg": np.nan,
            "delta_median": np.nan, "mad_pooled": np.nan,
            "robust_z": np.nan, "auc": np.nan
        }

    med_t = float(np.nanmedian(xt.values))
    med_b = float(np.nanmedian(xb.values))
    delta = med_t - med_b

    # MAD pooled (robust scale)
    combined = pd.concat([xt, xb], axis=0)
    med_c = float(np.nanmedian(combined.values))
    mad = float(np.nanmedian(np.abs(combined.values - med_c)))
    mad_pooled = mad if mad > 0 else np.nan
    robust_z = float(delta / mad_pooled) if mad_pooled and not np.isnan(mad_pooled) else np.nan

    # AUC via ranks on combined
    comb = pd.concat([xt, xb], axis=0)
    ranks = comb.rank(method="average")
    r_t = ranks.iloc[:n_t].sum()
    # U = sum_ranks_target - n_t*(n_t+1)/2
    U = float(r_t - (n_t * (n_t + 1) / 2.0))
    auc = float(U / (n_t * n_b))

    return {
        "n_target": n_t,
        "n_bg": n_b,
        "med_target": med_t,
        "med_bg": med_b,
        "delta_median": float(delta),
        "mad_pooled": float(mad_pooled) if not np.isnan(mad_pooled) else np.nan,
        "robust_z": float(robust_z) if not np.isnan(robust_z) else np.nan,
        "auc": float(auc)
    }

def compute_pathfinders(
    X: pd.DataFrame,
    target_mask: pd.Series,
    reliability: Optional[pd.DataFrame] = None,
    top_k: int = 25
) -> pd.DataFrame:
    """
    X: feature matrix (columns are elements), numeric with NaNs
    target_mask: True for target subset rows
    reliability: optional with missing_frac/censored_frac by element (for flags)
    """
    target_mask = target_mask.reindex(X.index).fillna(False).astype(bool)
    bg_mask = ~target_mask

    rows = []
    for col in X.columns:
        stats = robust_separation_stats(X.loc[target_mask, col], X.loc[bg_mask, col])
        rows.append({"element": col, **stats})

    out = pd.DataFrame(rows)

    # rank by |robust_z| primarily, then |auc-0.5|
    out["auc_strength"] = (out["auc"] - 0.5).abs()
    out["abs_robust_z"] = out["robust_z"].abs()

    # join reliability
    if reliability is not None and not reliability.empty:
        rel = reliability.copy()
        rel["element"] = rel["element"].astype(str)
        out = out.merge(rel[["element", "missing_frac", "censored_frac"]], on="element", how="left")
    else:
        out["missing_frac"] = np.nan
        out["censored_frac"] = np.nan

    # flags
    out["reliability_flag"] = ""
    out.loc[out["missing_frac"] >= 0.5, "reliability_flag"] = "High missing"
    out.loc[out["censored_frac"] >= 0.3, "reliability_flag"] = (out["reliability_flag"] + "; High <LOD").str.strip("; ")

    out = out.sort_values(["abs_robust_z", "auc_strength"], ascending=[False, False])
    return out.head(top_k).reset_index(drop=True)


# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="OSNACA Comparator", layout="wide")

st.markdown(
    """
    <style>
      .title {font-size: 2.0rem; font-weight: 800; margin-bottom: 0.2rem;}
      .sub {opacity: 0.85; margin-bottom: 1rem;}
      .pill {display:inline-block; padding: 2px 10px; border-radius: 999px; border: 1px solid rgba(255,255,255,0.15); opacity: 0.9; font-size: 0.85rem;}
      .muted {opacity: 0.8;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="title">OSNACA Reference Comparator</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Transparent, repeatable comparisons • Human-confirmed mappings • <LOD handled explicitly • Pathfinder analytics</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    st.caption("Run the app with:")
    st.code("python -m streamlit run app_osnaca_comparator.py", language="bash")

    base_dir = st.text_input("Reference folder", value=DEFAULT_BASE_DIR)
    osnaca_data_path = os.path.join(base_dir, DEFAULT_OSNACA_DATA)
    osnaca_meta_path = os.path.join(base_dir, DEFAULT_OSNACA_META)
    aca_path = os.path.join(base_dir, DEFAULT_ACA_CSV)

    st.divider()

    header_mode = st.selectbox("Upload header handling", ["auto", "header", "noheader"], index=0)
    similarity_metric = st.selectbox("Distance metric", ["euclidean", "cosine"], index=0)
    top_groups_n = st.slider("Top groups per sample", 10, 100, 30, 5)

    st.divider()
    st.subheader("Mapping behavior")
    use_cache = st.checkbox("Use persistent known-mappings cache", value=True)
    st.caption(f"Cache file: {cache_path(base_dir)}")

    st.divider()
    st.subheader("<LOD handling")
    lod_substitute = st.selectbox("Replace <LOD with", ["half", "lod", "zero"], index=0)

    if not HAS_RAPIDFUZZ:
        st.warning("rapidfuzz not installed → fuzzy matching disabled. Install: pip install rapidfuzz")

    st.divider()
    st.subheader("Optional: alias config")
    alias_cfg = st.file_uploader("Upload YAML alias config (optional)", type=["yml", "yaml"])


def load_aliases_from_yaml(file) -> Dict[str, List[str]]:
    if file is None:
        return DEFAULT_ELEMENT_ALIASES
    if not HAS_YAML:
        st.error("pyyaml not installed. Install: pip install pyyaml")
        st.stop()
    obj = yaml.safe_load(file)
    if not isinstance(obj, dict):
        return DEFAULT_ELEMENT_ALIASES
    out = {}
    for k, v in obj.items():
        if isinstance(k, str) and isinstance(v, list):
            out[k.strip().capitalize()] = [str(x).strip().lower() for x in v]
    merged = dict(DEFAULT_ELEMENT_ALIASES)
    merged.update(out)
    return merged

aliases = load_aliases_from_yaml(alias_cfg)


@st.cache_data(show_spinner=False)
def load_reference(osnaca_data_path: str, osnaca_meta_path: str, aca_path: str):
    osnaca_data = safe_read_excel(osnaca_data_path)
    osnaca_meta = safe_read_excel(osnaca_meta_path)
    aca_df = safe_read_csv(aca_path)
    aca_lookup = build_aca_lookup(aca_df)
    return osnaca_data, osnaca_meta, aca_lookup

try:
    with st.spinner("Loading OSNACA reference + metadata + ACA baseline..."):
        osnaca_data, osnaca_meta, aca_lookup = load_reference(osnaca_data_path, osnaca_meta_path, aca_path)
except Exception as e:
    st.error(f"Failed to load reference files: {e}")
    st.stop()

data_key, meta_key = find_join_key(osnaca_data, osnaca_meta)
group_col = choose_group_label_col(osnaca_meta)

c1, c2, c3 = st.columns([1, 1, 2])
with c1:
    st.markdown(f'<span class="pill">Join key: {data_key} ↔ {meta_key}</span>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<span class="pill">Group label: {group_col}</span>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<span class="pill">Auto≥{AUTO_ACCEPT_THRESHOLD} • Review {REVIEW_THRESHOLD_LOW}-{AUTO_ACCEPT_THRESHOLD-1} • Reject&lt;{REVIEW_THRESHOLD_LOW}</span>', unsafe_allow_html=True)

tabs = st.tabs(["📤 Upload & Map", "🏆 Results", "📊 Visuals", "🧭 Pathfinder", "⬇️ Downloads"])


# ==========================
# OSNACA mapping (fixed)
# ==========================
aca_elements = list_aca_elements(aca_lookup)

with st.sidebar:
    st.subheader("Reference mapping (OSNACA)")
    st.caption(
        "If OSNACA headers include units (e.g., Au_ppm), map them once here. "
        "Saved in cache to prevent 'too few elements in common' errors."
    )

osnaca_map = propose_mappings(osnaca_data, aca_lookup, base_dir, aliases, use_cache=use_cache)
osnaca_map["final_element"] = osnaca_map["proposed_element"].fillna("").astype(str).str.strip()
osnaca_map["final_unit"] = osnaca_map["detected_unit"].fillna("unknown").astype(str).str.strip().str.lower()
osnaca_map["final_confidence"] = osnaca_map["confidence"].fillna(0).astype(int)
osnaca_map["final_status"] = osnaca_map["status"].astype(str)

auto_ok = osnaca_map[(osnaca_map["final_element"] != "") & (osnaca_map["final_confidence"] >= AUTO_ACCEPT_THRESHOLD)].copy()
needs_ref_review = len(auto_ok) < 5

with st.sidebar.expander("OSNACA mapping table", expanded=needs_ref_review):
    st.caption("Adjust final_element/final_unit if needed (blank = ignore).")
    osnaca_editor = st.data_editor(
        osnaca_map[[
            "source_column", "std_name", "detected_unit",
            "proposed_element", "confidence", "reason", "status",
            "final_element", "final_unit"
        ]],
        use_container_width=True,
        hide_index=True,
        key="osnaca_map_editor",
        column_config={
            "final_element": st.column_config.SelectboxColumn(
                "final_element",
                options=[""] + aca_elements,
                help="Choose canonical element symbol."
            ),
            "final_unit": st.column_config.SelectboxColumn(
                "final_unit",
                options=CANON_UNITS,
                help="Unit used to convert to ppm."
            ),
        },
        disabled=["source_column", "std_name", "detected_unit", "proposed_element", "confidence", "reason", "status"]
    )

osnaca_final = osnaca_editor.copy()
osnaca_final["final_element"] = osnaca_final["final_element"].fillna("").astype(str).str.strip()
osnaca_final["final_unit"] = osnaca_final["final_unit"].fillna("unknown").astype(str).str.strip().str.lower()
osnaca_final["final_confidence"] = osnaca_final["confidence"].fillna(0).astype(int)

manual_mask = (osnaca_final["final_element"] != "") & (osnaca_final["status"] != "auto")
osnaca_final.loc[manual_mask, "final_status"] = "manual"
osnaca_final.loc[osnaca_final["status"] == "auto", "final_status"] = "auto"
osnaca_final.loc[osnaca_final["final_element"] == "", "final_status"] = "reject"

osnaca_final, os_conf_warn = resolve_conflicts(osnaca_final)
osnaca_apply = osnaca_final[osnaca_final["final_status"].isin(["auto", "manual", "review"])].copy()
osnaca_apply = osnaca_apply[osnaca_apply["final_status"] != "conflict"].copy()

osnaca_data_ppm, osnaca_element_cols, osnaca_reliability, os_warn = apply_confirmed_mapping(
    osnaca_data, osnaca_apply, lod_substitute=lod_substitute
)

if len(osnaca_element_cols) < 5:
    st.error(
        f"OSNACA mapping produced too few element columns ({len(osnaca_element_cols)}). "
        "Open sidebar → OSNACA mapping table → map more assay columns to elements."
    )
    st.stop()

if use_cache:
    cache_obj = load_mapping_cache(base_dir)
    for _, r in osnaca_apply.iterrows():
        src = str(r["source_column"])
        el = str(r["final_element"]).strip()
        unit = str(r["final_unit"]).strip().lower()
        if el:
            cache_obj["aliases"][src] = el
        if unit:
            cache_obj["units"][src] = unit
    save_mapping_cache(base_dir, cache_obj)

osnaca_feat_raw = apply_aca_log_ratio(osnaca_data_ppm, osnaca_element_cols, aca_lookup)

# OSNACA metadata join
meta_small = osnaca_meta.copy()
meta_small[meta_key] = normalise_join_values(meta_small[meta_key])
osnaca_key_series = normalise_join_values(osnaca_data[data_key])
meta_map = meta_small.set_index(meta_key)[group_col].to_dict()
osnaca_groups = osnaca_key_series.map(meta_map)
group_labels = pd.Series(osnaca_groups).fillna("Unknown").astype(str)


# =============================
# Upload tab
# =============================
with tabs[0]:
    st.subheader("Upload project dataset(s)")
    uploaded_files = st.file_uploader("Upload CSV/XLSX/XLS", type=["csv", "xlsx", "xls"], accept_multiple_files=True)
    st.caption("You must confirm mappings before analysis runs (defensible + no silent guessing).")
    run_btn = st.button("✅ Confirm mapping & Run analysis", type="primary", use_container_width=True)

    if not uploaded_files:
        st.info("Upload at least one dataset to continue.")
        st.stop()

# Build per-upload mapping UI
project_items = []
mapping_reports = []

with tabs[0]:
    st.markdown("### Mapping review (per file)")
    st.caption("Auto (≥90) is pre-filled. Mid (70–89) is shown, and you can override before running.")

for uf in uploaded_files:
    uf.seek(0)
    proj_df = read_uploaded_table(uf, header_mode=header_mode)

    mapping = propose_mappings(proj_df, aca_lookup, base_dir, aliases, use_cache=use_cache)
    mapping["final_element"] = mapping["proposed_element"].fillna("").astype(str).str.strip()
    mapping["final_unit"] = mapping["detected_unit"].fillna("unknown").astype(str).str.strip().str.lower()
    mapping["final_confidence"] = mapping["confidence"].fillna(0).astype(int)
    mapping["final_status"] = mapping["status"].astype(str)

    with tabs[0]:
        st.markdown(f"#### `{uf.name}`")
        st.write("Preview:")
        st.dataframe(proj_df.head(8), use_container_width=True)

        n_auto = int((mapping["status"] == "auto").sum())
        n_review = int((mapping["status"] == "review").sum())
        n_reject = int((mapping["status"] == "reject").sum())
        a, b, c = st.columns(3)
        a.metric("Auto", n_auto)
        b.metric("Needs review", n_review)
        c.metric("Rejected", n_reject)

        edited = st.data_editor(
            mapping[[
                "source_column", "std_name", "detected_unit",
                "proposed_element", "confidence", "reason", "status",
                "final_element", "final_unit"
            ]],
            use_container_width=True,
            hide_index=True,
            key=f"map_editor_{uf.name}",
            column_config={
                "final_element": st.column_config.SelectboxColumn(
                    "final_element",
                    options=[""] + aca_elements,
                    help="Manual override element (blank = ignore)."
                ),
                "final_unit": st.column_config.SelectboxColumn(
                    "final_unit",
                    options=CANON_UNITS,
                    help="Unit for conversion to ppm."
                ),
            },
            disabled=["source_column", "std_name", "detected_unit", "proposed_element", "confidence", "reason", "status"]
        )

        report_df = edited.copy()
        report_df.insert(0, "project_file", uf.name)
        mapping_reports.append(report_df)

    project_items.append({"file": uf.name, "df": proj_df, "edited": edited})

if not run_btn:
    st.stop()


# =============================
# After confirm: compute per file analysis
# =============================
ranked_frames = []
pca_frames = []
project_reliability_frames = []
project_feature_frames = []   # store normalized feature matrices for pathfinder
project_best_frames = []      # store best match per sample for target definition
top3_by_file = {}             # top3 deposits per file (for pathfinder ref analysis)
warnings_by_file = {}

cache_obj = load_mapping_cache(base_dir) if use_cache else {"aliases": {}, "units": {}}

# Prepare OSNACA aligned + imputed for repeated use
# (Later we align per project because each project may have different column overlaps)
for item in project_items:
    uf_name = item["file"]
    proj_df = item["df"]
    edited = item["edited"].copy()

    final_map = edited.copy()
    final_map["final_element"] = final_map["final_element"].fillna("").astype(str).str.strip()
    final_map["final_unit"] = final_map["final_unit"].fillna("unknown").astype(str).str.strip().str.lower()
    final_map["final_confidence"] = pd.to_numeric(final_map.get("confidence", 0), errors="coerce").fillna(0).astype(int)

    manual_mask = (final_map["final_element"] != "") & (final_map["status"] != "auto")
    final_map.loc[manual_mask, "final_status"] = "manual"
    final_map.loc[final_map["status"] == "auto", "final_status"] = "auto"
    final_map.loc[final_map["final_element"] == "", "final_status"] = "reject"

    final_map, conflict_warn = resolve_conflicts(final_map)
    apply_df = final_map[final_map["final_status"].isin(["auto", "manual", "review"])].copy()
    apply_df = apply_df[apply_df["final_status"] != "conflict"].copy()

    proj_ppm, proj_elements, proj_reliability, map_warn = apply_confirmed_mapping(
        proj_df, apply_df, lod_substitute=lod_substitute
    )

    if len(proj_elements) == 0:
        st.error(f"`{uf_name}`: No element columns were confirmed. Map at least a few elements.")
        st.stop()

    if use_cache:
        for _, r in apply_df.iterrows():
            src = str(r["source_column"])
            el = str(r["final_element"]).strip()
            unit = str(r["final_unit"]).strip().lower()
            if el:
                cache_obj["aliases"][src] = el
            if unit:
                cache_obj["units"][src] = unit

    # Intersection with OSNACA
    common = sorted(list(set(proj_elements).intersection(set(osnaca_element_cols))))
    if len(common) < 3:
        st.error(
            f"`{uf_name}`: Too few elements in common with OSNACA after mapping ({len(common)}). "
            "Map more elemental columns that exist in ACA and OSNACA."
        )
        st.stop()

    # Normalize to ACA log-ratio space
    proj_feat_raw = apply_aca_log_ratio(proj_ppm, common, aca_lookup)
    ref_feat_raw = osnaca_feat_raw[common].copy()

    ref_feat, proj_feat, kept = align_feature_space(ref_feat_raw, proj_feat_raw)
    if len(kept) < 3:
        st.error(f"`{uf_name}`: Too few usable elements after cleaning/normalisation.")
        st.stop()

    ref_f, proj_f = impute_with_ref_medians(ref_feat, proj_feat)

    # Similarity
    dist = pairwise_distances(proj_f.values, ref_f.values, metric=similarity_metric)
    sim = 1.0 / (1.0 + dist) if similarity_metric == "euclidean" else (1.0 - dist)

    # Aggregate similarity by reference group per sample
    rows = []
    for i in range(sim.shape[0]):
        row = pd.DataFrame({
            "group": group_labels.values,
            "similarity": sim[i, :],
            "distance": dist[i, :],
        })
        agg = row.groupby("group", as_index=False).agg(
            mean_similarity=("similarity", "mean"),
            median_distance=("distance", "median"),
            n_reference_samples=("group", "count"),
        )
        agg = agg.sort_values(["median_distance", "mean_similarity"], ascending=[True, False]).reset_index(drop=True)
        agg.insert(0, "project_sample_index", i)
        agg.insert(0, "project_file", uf_name)
        rows.append(agg.head(top_groups_n))
    ranked = pd.concat(rows, ignore_index=True)
    ranked_frames.append(ranked)

    # Best group per sample for target definition
    best = ranked.sort_values(["project_sample_index", "median_distance"], ascending=True)\
                 .groupby("project_sample_index", as_index=False).head(1).copy()
    best["best_similarity"] = best["mean_similarity"]
    project_best_frames.append(best)

    # Determine top 3 deposits overall for this project file
    # Use top decile samples (by best_similarity) and average similarity per group within that subset
    n_samples = len(best)
    if n_samples >= 10:
        cutoff = np.nanquantile(best["best_similarity"].values, 0.90)
    else:
        cutoff = np.nanquantile(best["best_similarity"].values, 0.75) if n_samples >= 4 else np.nanmin(best["best_similarity"].values)
    target_idxs = best.loc[best["best_similarity"] >= cutoff, "project_sample_index"].tolist()

    ranked_target = ranked[ranked["project_sample_index"].isin(target_idxs)].copy()
    top3 = ranked_target.groupby("group", as_index=False).agg(avg_sim=("mean_similarity", "mean"),
                                                              med_dist=("median_distance", "median"),
                                                              n=("project_sample_index", "nunique"))\
                        .sort_values(["med_dist", "avg_sim"], ascending=[True, False]).head(3)
    top3_by_file[uf_name] = top3["group"].tolist()

    # PCA projection
    pca = PCA(n_components=2, random_state=42)
    pca.fit(ref_f.values)
    ref_pca = pca.transform(ref_f.values)
    proj_pca = pca.transform(proj_f.values)

    ref_plot = pd.DataFrame({
        "PC1": ref_pca[:, 0],
        "PC2": ref_pca[:, 1],
        "Type": "OSNACA (reference)",
        "Group": group_labels.values,
        "project_file": uf_name
    })
    proj_plot = pd.DataFrame({
        "PC1": proj_pca[:, 0],
        "PC2": proj_pca[:, 1],
        "Type": f"Project ({uf_name})",
        "Group": ["Project"] * len(proj_pca),
        "project_file": uf_name
    })
    pca_frames.append(ref_plot)
    pca_frames.append(proj_plot)

    # Store for Pathfinder (project feature space and reliability)
    proj_reliability = proj_reliability.copy()
    proj_reliability.insert(0, "project_file", uf_name)
    project_reliability_frames.append(proj_reliability)

    proj_feat_store = proj_f.copy()
    proj_feat_store.insert(0, "project_sample_index", np.arange(len(proj_f)))
    proj_feat_store.insert(0, "project_file", uf_name)
    project_feature_frames.append(proj_feat_store)

    # Store warnings
    warnings_by_file[uf_name] = conflict_warn + map_warn + os_conf_warn + os_warn

# Save cache
if use_cache:
    try:
        save_mapping_cache(base_dir, cache_obj)
    except Exception as e:
        st.warning(f"Could not save mapping cache: {e}")

all_ranked = pd.concat(ranked_frames, ignore_index=True)
all_pca = pd.concat(pca_frames, ignore_index=True)
all_best = pd.concat(project_best_frames, ignore_index=True) if project_best_frames else pd.DataFrame()
all_proj_feat = pd.concat(project_feature_frames, ignore_index=True) if project_feature_frames else pd.DataFrame()
all_proj_rel = pd.concat(project_reliability_frames, ignore_index=True) if project_reliability_frames else pd.DataFrame()
mapping_report = pd.concat(mapping_reports, ignore_index=True) if mapping_reports else pd.DataFrame()


# =============================
# RESULTS TAB
# =============================
with tabs[1]:
    st.subheader("Ranked similarity outputs (distance-based, auditable)")
    st.dataframe(all_ranked, use_container_width=True)

    # Best match chart
    best_overall = all_ranked.sort_values(["project_file", "project_sample_index", "median_distance"], ascending=True)\
                             .groupby(["project_file", "project_sample_index"], as_index=False).head(1)
    fig_best = px.bar(
        best_overall,
        x="project_sample_index",
        y="mean_similarity",
        color="group",
        facet_col="project_file",
        title="Best matching reference group per project sample (by median distance)"
    )
    st.plotly_chart(fig_best, use_container_width=True)

    for fn, warns in warnings_by_file.items():
        if warns:
            with st.expander(f"Warnings for {fn}", expanded=False):
                for w in warns:
                    st.write(f"- {w}")


# =============================
# VISUALS TAB
# =============================
with tabs[2]:
    st.subheader("2D comparison visual (PCA projection)")
    fig = px.scatter(
        all_pca,
        x="PC1",
        y="PC2",
        color="Type",
        hover_data=["Group", "project_file"],
        title="PCA: OSNACA reference space + projected project samples"
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================
# PATHFINDER TAB
# =============================
with tabs[3]:
    st.subheader("Pathfinder analysis")
    st.caption("A pathfinder is an element (column) that robustly separates a target subset from background. Outputs below are visual-first and auditable.")

    if all_proj_feat.empty or all_best.empty:
        st.info("No project features available.")
        st.stop()

    # Choose which project file to inspect
    project_files = sorted(all_proj_feat["project_file"].unique().tolist())
    sel_file = st.selectbox("Choose project file", project_files, index=0)

    # Pull project feature matrix (ACA log-ratio, imputed) for this file
    pf = all_proj_feat[all_proj_feat["project_file"] == sel_file].copy()
    pf = pf.set_index("project_sample_index")
    feat_cols = [c for c in pf.columns if c not in {"project_file"}]
    Xp = pf[feat_cols].copy()

    # Best matches for this file
    bf = all_best[all_best["project_file"] == sel_file].copy()
    bf = bf.sort_values("project_sample_index")

    # Target definition controls
    st.markdown("### 1) Pathfinders in the uploaded data")
    st.markdown(
        "<div class='muted'>Target subset defaults to top decile of samples by strongest match to OSNACA. Background is all other eligible samples.</div>",
        unsafe_allow_html=True
    )

    # Determine target mask = top decile by best_similarity
    n_samples = len(bf)
    if n_samples >= 10:
        q = 0.90
    else:
        q = 0.75 if n_samples >= 4 else 0.50

    cutoff = float(np.nanquantile(bf["best_similarity"].values, q))
    target_idxs = bf.loc[bf["best_similarity"] >= cutoff, "project_sample_index"].astype(int).tolist()
    target_mask = Xp.index.to_series().isin(target_idxs)

    # Auditable counts
    cA, cB, cC = st.columns(3)
    cA.metric("Target definition", f"Top {int((1-q)*100)}% (≈ top decile)" if q == 0.90 else f"Top quantile q={q}")
    cB.metric("Target n", int(target_mask.sum()))
    cC.metric("Background n", int((~target_mask).sum()))

    # Reliability for this project file
    rel = all_proj_rel[all_proj_rel["project_file"] == sel_file].copy()
    rel = rel[["element", "missing_frac", "censored_frac"]].copy() if not rel.empty else None

    topk = st.slider("How many pathfinders to show", 10, 50, 25, 5, key="pf_topk_project")
    pf_project = compute_pathfinders(Xp, target_mask, reliability=rel, top_k=topk)

    # Plot bar chart (robust_z)
    fig_pf_proj = px.bar(
        pf_project.assign(direction=np.where(pf_project["robust_z"] >= 0, "Higher in target", "Lower in target")),
        x="abs_robust_z",
        y="element",
        orientation="h",
        color="direction",
        hover_data=["robust_z", "auc", "missing_frac", "censored_frac", "reliability_flag", "n_target", "n_bg"],
        title="Project pathfinders ranked by robust separation (|robust_z|)"
    )
    st.plotly_chart(fig_pf_proj, use_container_width=True)

    st.dataframe(pf_project, use_container_width=True)

    st.markdown("### 2) Pathfinders in the top 3 matched reference deposits")
    top3 = top3_by_file.get(sel_file, [])
    if not top3:
        st.info("No top-3 deposits identified.")
        st.stop()

    st.write(f"Top 3 deposits for `{sel_file}`:", top3)

    # Build reference feature matrix aligned to this project's feature columns
    # Use the same columns present in Xp (these are the kept columns)
    Xref = osnaca_feat_raw[feat_cols].copy()
    Xref_f, _ = impute_with_ref_medians(Xref, Xref)  # fill using its own medians for stability

    # For each deposit, compute pathfinders deposit vs rest
    ref_pf_tables = []
    for dep in top3:
        dep_mask = (group_labels.values == dep)
        dep_mask = pd.Series(dep_mask, index=Xref_f.index)

        pf_dep = compute_pathfinders(Xref_f, dep_mask, reliability=None, top_k=topk)
        pf_dep.insert(0, "deposit", dep)
        ref_pf_tables.append(pf_dep)

        fig_dep = px.bar(
            pf_dep.assign(direction=np.where(pf_dep["robust_z"] >= 0, "Higher in deposit", "Lower in deposit")),
            x="abs_robust_z",
            y="element",
            orientation="h",
            color="direction",
            hover_data=["robust_z", "auc", "n_target", "n_bg"],
            title=f"Reference pathfinders for deposit: {dep} (vs rest of OSNACA)"
        )
        st.plotly_chart(fig_dep, use_container_width=True)

    ref_pf_all = pd.concat(ref_pf_tables, ignore_index=True) if ref_pf_tables else pd.DataFrame()

    st.markdown("### 3) Overlap + what to assay next (missing/heavily censored)")
    # Overlap: compare top project elements vs each deposit's top elements
    proj_set = set(pf_project["element"].tolist())

    overlap_rows = []
    for dep in top3:
        dep_top = ref_pf_all[ref_pf_all["deposit"] == dep].copy()
        dep_set = set(dep_top["element"].tolist())
        shared = sorted(list(proj_set.intersection(dep_set)))
        only_ref = sorted(list(dep_set - proj_set))
        overlap_rows.append({
            "deposit": dep,
            "shared_pathfinders": ", ".join(shared[:50]),
            "n_shared": len(shared),
            "ref_only_pathfinders": ", ".join(only_ref[:50]),
            "n_ref_only": len(only_ref)
        })

    overlap_df = pd.DataFrame(overlap_rows)
    st.dataframe(overlap_df, use_container_width=True)

    # Identify "important reference columns missing or heavily censored in project"
    # Strategy:
    # - take union of top reference pathfinders across top3
    # - mark project reliability: missing_frac >=0.5 or censored_frac >=0.3
    ref_union = sorted(list(set(ref_pf_all["element"].tolist())))
    proj_rel_map = {}
    if rel is not None:
        for _, r in rel.iterrows():
            proj_rel_map[str(r["element"])] = (float(r["missing_frac"]), float(r["censored_frac"]))

    gap_rows = []
    for el in ref_union:
        miss, cens = proj_rel_map.get(el, (np.nan, np.nan))
        flag = ""
        if np.isnan(miss):
            flag = "Not present / unmapped"
        else:
            if miss >= 0.5:
                flag = "High missing"
            if cens >= 0.3:
                flag = (flag + "; High <LOD").strip("; ")
        if flag:
            gap_rows.append({"element": el, "project_missing_frac": miss, "project_censored_frac": cens, "flag": flag})

    gaps = pd.DataFrame(gap_rows).sort_values(["flag", "element"]).reset_index(drop=True)

    fig_gaps = px.bar(
        gaps.assign(score=np.where(gaps["flag"].str.contains("Not present"), 2,
                                   np.where(gaps["flag"].str.contains("High missing"), 1.5, 1.0))),
        x="score",
        y="element",
        orientation="h",
        hover_data=["project_missing_frac", "project_censored_frac", "flag"],
        title="Reference-important elements that are missing or unreliable in the project (assay-next candidates)"
    )
    st.plotly_chart(fig_gaps, use_container_width=True)
    st.dataframe(gaps, use_container_width=True)

    # Heatmap overlap view: rows=elements, cols=Project + deposits (presence in top lists)
    st.markdown("### 4) Overlap heatmap (top lists)")
    heat_elems = sorted(list(set(pf_project["element"].tolist() + ref_union)))
    heat = pd.DataFrame({"element": heat_elems}).set_index("element")
    heat["Project"] = heat.index.isin(pf_project["element"]).astype(int)
    for dep in top3:
        heat[dep] = heat.index.isin(ref_pf_all[ref_pf_all["deposit"] == dep]["element"]).astype(int)

    fig_heat = px.imshow(
        heat.T,
        aspect="auto",
        title="Presence (1) of each element in top pathfinder lists: Project vs Top 3 deposits"
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# =============================
# DOWNLOADS TAB
# =============================
with tabs[4]:
    st.subheader("Downloads")
    st.download_button(
        "Download ranked similarity (CSV)",
        data=all_ranked.to_csv(index=False).encode("utf-8"),
        file_name="ranked_similarity_groups.csv",
        mime="text/csv"
    )
    st.download_button(
        "Download PCA coordinates (CSV)",
        data=all_pca.to_csv(index=False).encode("utf-8"),
        file_name="pca_coordinates.csv",
        mime="text/csv"
    )
    st.download_button(
        "Download mapping report (CSV)",
        data=mapping_report.to_csv(index=False).encode("utf-8"),
        file_name="mapping_report.csv",
        mime="text/csv"
    )

st.success("Done. Mappings are confirmed + cached, <LOD handled explicitly, similarity + PCA + Pathfinder analytics generated.")
