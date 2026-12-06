from pathlib import Path
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium
from streamlit_folium import st_folium

# =========================================================
# 1. 기본 설정과 공통 함수
# =========================================================
st.set_page_config(page_title="서울 주차 현황·공영주차장 탐색", page_icon="🅿️", layout="wide")
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "parking.csv"
STATS_PATH = HERE / "parking_stats_2025.csv"
AREA_PATH = HERE / "district_area_2025.csv"
NAVY, BLUE, TEAL, ORANGE = "#203B60", "#2874B8", "#169B80", "#D17C24"
FEE_ORDER = ["유료", "무료", "혼합", "기타·미상"]
FEE_COLORS = dict(zip(FEE_ORDER, [BLUE, TEAL, "#E5A231", "#8A96A8"]))
DISTRICTS = sorted([
    "종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "중랑구", "성북구",
    "강북구", "도봉구", "노원구", "은평구", "서대문구", "마포구", "양천구", "강서구",
    "구로구", "금천구", "영등포구", "동작구", "관악구", "서초구", "강남구", "송파구", "강동구"
])


def clean_number(series):
    text = series.astype(str).str.replace(",", "", regex=False)
    for unit in ["원", "분", "%"]:
        text = text.str.replace(unit, "", regex=False)
    values = pd.to_numeric(text.str.strip(), errors="coerce")
    return values.where(np.isfinite(values))


def fmt_num(value, suffix="", digits=None):
    if pd.isna(value) or not np.isfinite(float(value)):
        return "정보 없음"
    value = float(value)
    if digits is not None:
        return f"{value:,.{digits}f}{suffix}"
    return f"{value:,.0f}{suffix}" if value.is_integer() else f"{value:,.1f}{suffix}"


def safe_ratio(value, denominator):
    if pd.isna(denominator) or not np.isfinite(denominator) or denominator <= 0:
        return np.nan
    return value / denominator


def insight(text):
    st.markdown('<div class="insight">' + html.escape(text) + '</div>', unsafe_allow_html=True)


def note(text):
    st.markdown('<div class="note">' + html.escape(text) + '</div>', unsafe_allow_html=True)


def style(fig, height=410):
    fig.update_layout(
        template="plotly_white", height=height,
        font=dict(family="Arial, sans-serif", size=13, color=NAVY),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=20, r=30, t=55, b=35), hoverlabel=dict(font_size=13)
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#E8EDF2", zeroline=False, automargin=True)
    return fig


def show(fig, key, is_map=False):
    config = {"displaylogo": False}
    if is_map:
        config["scrollZoom"] = False
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config=config)


def detect_col(df, candidates):
    return next((col for col in candidates if col in df.columns), None)


def validate_districts(frame):
    actual = set(frame["자치구"])
    duplicates = frame.loc[frame["자치구"].duplicated(keep=False), "자치구"].unique().tolist()
    missing, extra = sorted(set(DISTRICTS) - actual), sorted(actual - set(DISTRICTS))
    if missing or extra or duplicates:
        raise ValueError(f"누락된 자치구: {missing} / 추가된 이름: {extra} / 중복된 이름: {duplicates}")


@st.cache_data
def read_data(path_string, modified_time):
    return pd.read_csv(path_string, encoding="cp949", low_memory=False)


@st.cache_data
def read_parking_stats(path_string, modified_time):
    first = pd.read_csv(path_string, encoding="utf-8-sig", header=None, nrows=1)
    years = pd.to_numeric(first.iloc[0, -3:].astype(str).str.replace("년", "", regex=False).str.strip(), errors="coerce")
    if len(years) != 3 or not years.eq(2025).all():
        raise ValueError("마지막 세 열의 기준 연도가 2025년인지 확인해 주세요.")
    stats = pd.read_csv(path_string, encoding="utf-8-sig", header=1)
    stats.columns = stats.columns.str.strip()
    district_col = detect_col(stats, ["자치구별(2)", "자치구별"])
    column_map = {
        district_col: "자치구", "자동차등록대수 (대)": "자동차등록대수",
        "주차면수 (면수)": "통계주차면수", "주차장확보율 (%)": "확보율"
    }
    missing = [str(col) for col in column_map if col not in stats.columns]
    if missing:
        raise ValueError("필요한 통계 열이 없습니다: " + ", ".join(missing))
    stats = stats[list(column_map)].rename(columns=column_map).copy()
    stats["자치구"] = stats["자치구"].astype(str).str.strip()
    stats = stats.loc[~stats["자치구"].isin(["총계", "소계", "서울시"])].copy()
    validate_districts(stats)
    numeric = ["자동차등록대수", "통계주차면수", "확보율"]
    for col in numeric:
        stats[col] = clean_number(stats[col])
    if stats[numeric].isna().any().any():
        raise ValueError("통계 값에 빈 값이나 유효하지 않은 숫자가 있습니다.")
    if stats["자동차등록대수"].le(0).any() or stats["통계주차면수"].lt(0).any():
        raise ValueError("자동차등록대수 또는 주차면수를 확인해 주세요.")
    calculated_rate = stats["통계주차면수"] / stats["자동차등록대수"] * 100
    if (calculated_rate - stats["확보율"]).abs().gt(0.051).any():
        raise ValueError("주차면수와 자동차등록대수의 확보율 계산이 맞지 않습니다.")
    return stats.sort_values("자치구").reset_index(drop=True)


@st.cache_data
def read_area_data(path_string, modified_time):
    first = pd.read_csv(path_string, encoding="utf-8-sig", header=None, nrows=1)
    years = pd.to_numeric(first.iloc[0, 2:].astype(str).str.replace("년", "", regex=False).str.strip(), errors="coerce")
    if years.empty or not years.eq(2025).all():
        raise ValueError("2025년 자료만 선택한 면적 CSV가 필요합니다.")
    area = pd.read_csv(path_string, encoding="utf-8-sig", header=2)
    area.columns = area.columns.str.strip()
    needed = ["자치구별(2)", "면적 (km²)"]
    if not set(needed).issubset(area.columns):
        raise ValueError("면적 CSV에서 '자치구별(2)'와 '면적 (km²)' 열을 찾지 못했습니다.")
    area = area[needed].rename(columns={needed[0]: "자치구", needed[1]: "면적_km2"}).copy()
    area["자치구"] = area["자치구"].astype(str).str.strip()
    area = area.loc[~area["자치구"].isin(["소계", "총계", "서울시"])].copy()
    validate_districts(area)
    area["면적_km2"] = clean_number(area["면적_km2"])
    if area["면적_km2"].isna().any() or area["면적_km2"].le(0).any():
        raise ValueError("면적에 결측값 또는 유효하지 않은 값이 있습니다.")
    return area


# =========================================================
# 2. 첫 화면: 대상·목적·탐색 순서
# =========================================================
st.markdown("""
<style>
.block-container {max-width:1420px; padding-top:1.5rem; padding-bottom:3rem;}
[data-testid="stMetric"] {border:1px solid #dbe4ed; border-radius:16px; padding:16px 18px; background:white; color:#203B60;}
.hero {background:linear-gradient(115deg,#142942,#244e70); border-radius:22px; padding:30px 34px; margin-bottom:16px;}
.hero .eyebrow {
    color: #8de0d1;
    font-size: 12px;
    letter-spacing: 1px;
    font-weight: 700;
    line-height: 1.8;
    padding-top: 6px;
    padding-bottom: 4px;
    overflow: visible;
}

.hero h1 {
    color: white;
    font-size: 32px;
    line-height: 1.6;
    margin: 0 0 10px;
    padding-top: 8px;
    padding-bottom: 4px;
    overflow: visible;
}

.hero p {color:#d8e4f0; font-size:15px; line-height:1.7; margin:0;}
.insight,.note {padding:12px 16px; border-radius:0 10px 10px 0; margin:8px 0; line-height:1.75;}
.insight {border-left:4px solid #169B80; background:#edf8f5; color:#183e37;}
.note {border-left:4px solid #2874B8; background:#eef5fb; color:#203B60;}
</style>
<div class="hero">
<div class="eyebrow">SEOUL PARKING / PUBLIC DATA EXPLORER</div>
<h1>서울의 주차 현황 비교<br>자동차 수·지역 면적부터 공영주차장 탐색까지</h1>
<p>서울 자치구의 주차 현황이 궁금한 시민을 위한 대시보드입니다.
주차면수의 총량과 자동차 수·면적을 고려한 차이를 비교하고,
관심 지역의 공영주차장 규모·요금 유형·위치를 확인해 보세요.</p>
</div>
""", unsafe_allow_html=True)
st.caption("출처: 서울시 주차장 확보율·행정구역(구별) 통계(2025년) · 공공데이터포털 전국주차장정보표준데이터 | 실시간 빈자리 정보는 제공하지 않습니다.")
note("탐색 순서: ① 자치구별 주차 현황 비교 → ② 관심 지역의 공영주차장 특성 확인 → ③ 조건에 맞는 주차장 위치·목록 탐색")

# =========================================================
# 3. 자료 검증·정제·연결
# =========================================================
for path in [DATA_PATH, STATS_PATH, AREA_PATH]:
    if not path.exists():
        st.error(f"app.py와 같은 폴더에 {path.name}를 넣어 주세요.")
        st.stop()
try:
    data = read_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    parking_stats = read_parking_stats(str(STATS_PATH), STATS_PATH.stat().st_mtime_ns)
    district_area = read_area_data(str(AREA_PATH), AREA_PATH.stat().st_mtime_ns)
except (ValueError, OSError) as error:
    st.error(f"데이터 파일 확인이 필요합니다: {error}")
    st.stop()

required = ["소재지도로명주소", "소재지지번주소", "주차장구분", "주차장명", "주차구획수", "요금정보", "위도", "경도"]
missing = [col for col in required if col not in data.columns]
if missing:
    st.error("공영주차장 CSV에 필수 열이 없습니다: " + ", ".join(missing))
    st.stop()
road = data["소재지도로명주소"].fillna("").astype(str).str.strip()
lot = data["소재지지번주소"].fillna("").astype(str).str.strip()
is_seoul = road.str.startswith("서울특별시") | lot.str.startswith("서울특별시")
is_public = data["주차장구분"].fillna("").astype(str).str.strip().eq("공영")
seoul = data.loc[is_seoul & is_public].copy()
road_gu = road.str.extract(r"^서울특별시\s+(\S+구)", expand=False)
lot_gu = lot.str.extract(r"^서울특별시\s+(\S+구)", expand=False)
# 자치구가 알려진 25개 구에 속하는지 확인한 뒤 지번주소로 보완
road_gu = road_gu.where(road_gu.isin(DISTRICTS))
lot_gu = lot_gu.where(lot_gu.isin(DISTRICTS))
seoul["자치구"] = road_gu.fillna(lot_gu).loc[seoul.index]
seoul["주소"] = road.where(road.ne(""), lot).loc[seoul.index]
seoul["주차장명"] = seoul["주차장명"].fillna("").astype(str).str.strip().replace("", "이름 미상")
seoul["규모_면"] = clean_number(seoul["주차구획수"])
seoul["규모_면"] = seoul["규모_면"].where(seoul["규모_면"].ge(0))
fee_raw = seoul["요금정보"].fillna("").astype(str).str.strip()
seoul["요금유형"] = fee_raw.where(fee_raw.isin(FEE_ORDER[:3]), "기타·미상")
for col in ["위도", "경도"]:
    seoul[col] = pd.to_numeric(seoul[col], errors="coerce")
seoul["원자료행"] = seoul.index + 2
seoul["행ID"] = seoul["원자료행"].astype(str)

district_summary = seoul.dropna(subset=["자치구"]).groupby("자치구").agg(
    데이터건수=("주차장명", "size"),
    총주차면=("규모_면", lambda values: values.sum(min_count=1)),
    중앙주차면=("규모_면", "median"), 평균주차면=("규모_면", "mean"),
    무료건수=("요금유형", lambda values: values.eq("무료").sum())
).reset_index()
district_summary["무료비율"] = district_summary["무료건수"] / district_summary["데이터건수"] * 100
metric_specs = [
    ("주차장 등록 건수", "데이터건수", "건", 0),
    ("총 주차면수", "총주차면", "면", 0),
    ("주차장 규모 중앙값", "중앙주차면", "면", 1),
    ("무료 비율", "무료비율", "%", 1)
]
city_means = {col: district_summary[col].mean() for _, col, _, _ in metric_specs}
parking_area = parking_stats.merge(district_area, on="자치구", how="left", validate="one_to_one")
parking_area["면적당주차면수"] = parking_area["통계주차면수"] / parking_area["면적_km2"]
district_linked = parking_area.merge(district_summary, on="자치구", how="left", validate="one_to_one", indicator="연결상태")

# =========================================================
# 4. 선택과 필터: 지역 분석은 전체 기록, 찾기·목록은 필터 결과
# =========================================================
with st.sidebar:
    st.markdown("### 🅿️ 서울 주차 데이터")
    selected_district = st.selectbox("분석할 자치구", DISTRICTS, index=DISTRICTS.index("동대문구"))
    st.divider()
    st.markdown("#### 공영주차장 검색 조건")
    st.divider()
    st.caption(
        "이 자치구 선택은 ‘자치구별 주차 현황’과 "
        "‘공영주차장 특성’에 적용됩니다. "
        "후보 표와 중앙값은 서울 전체 기준으로 고정되며, "
        "선택한 자치구의 해석과 그래프 강조 표시가 바뀝니다. "
        "주차장 검색 조건은 ‘공영주차장 탐색’ 화면에서 따로 설정하세요."
    )
view = seoul.loc[seoul["자치구"].eq(selected_district)].copy()
summary_rows = district_summary.loc[district_summary["자치구"].eq(selected_district)]
summary_row = None if summary_rows.empty else summary_rows.iloc[0]
stats_row = parking_stats.set_index("자치구").loc[selected_district]

# 상세 차트는 펼치기로 구분하고, 필터 적용 범위는 모든 탭에서 일관되게 유지합니다.
tab_search, tab2, tab3, tab4 = st.tabs(
    [
        "📍 공영주차장 탐색",
        "📊 자치구별 주차 현황",
        "🔎 공영주차장 특성",
        "📋 해석과 한계"
    ]
)

with tab_search:
    st.markdown("### 공영주차장 탐색")

    st.caption(
        "CSV에 수록된 서울 공영주차장을 탐색합니다. "
        "방문할 장소가 정해졌다면 ‘목적지 주변’을, "
        "특정 자치구 전체를 살펴보려면 ‘자치구 전체’를 선택하세요."
    )

    tab0, tab1 = st.tabs(
        [
            "📍 목적지 주변",
            "🗺️ 자치구 전체"
        ]
    )
with tab1:
    st.markdown("#### 자치구 전체 검색 조건")

    search_col1, search_col2, search_col3 = st.columns(3)

    search_districts = sorted(
        seoul["자치구"].dropna().unique().tolist()
    )

    search_default_index = (
        search_districts.index("동대문구")
        if "동대문구" in search_districts
        else 0
    )

    with search_col1:
        search_district = st.selectbox(
            "검색할 자치구",
            options=search_districts,
            index=search_default_index,
            key="district_search_gu"
        )

    with search_col2:
        available_fee_types = [
            fee_type
            for fee_type in FEE_ORDER
            if seoul["요금유형"].eq(fee_type).any()
        ]

        selected_fee_types = st.multiselect(
            "요금 유형",
            options=available_fee_types,
            default=available_fee_types,
            key="district_search_fees"
        )

    with search_col3:
        min_spaces = st.number_input(
            "최소 주차면수",
            min_value=0,
            value=0,
            step=10,
            key="district_search_min_spaces"
        )

    search_view = seoul.loc[
        seoul["자치구"].eq(search_district)
    ].copy()

    filtered_view = search_view.loc[
        search_view["요금유형"].isin(selected_fee_types)
        & np.isfinite(search_view["규모_면"])
        & search_view["규모_면"].ge(min_spaces)
    ].copy()

    st.caption(
        "위 조건은 이 화면의 지도·규모 TOP 10·검색 결과 목록·CSV에 "
        "적용됩니다. 왼쪽의 분석용 자치구 선택과는 별도로 작동합니다."
    )

    st.divider()



# =========================================================
# 목적지 주변 공영주차장 탐색
# =========================================================

def distance_meters(lat, lon, latitudes, longitudes):
    """하버사인 공식으로 두 좌표 사이의 직선거리(m)를 계산합니다."""
    earth_radius = 6_371_000

    lat1 = np.radians(float(lat))
    lon1 = np.radians(float(lon))
    lat2 = np.radians(latitudes.to_numpy(dtype=float))
    lon2 = np.radians(longitudes.to_numpy(dtype=float))

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    return (
        earth_radius
        * 2
        * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    )


with tab0:

    st.markdown("### 내 목적지 주변 공영주차장 비교")

    st.write(
        "방문할 위치를 지도에서 선택하고, 주변에 수록된 공영주차장을 "
        "거리·규모·요금 유형으로 비교해 보세요."
    )

    st.caption(
        "서울 전체 공영주차장 수록 기록에서 목적지 주변 후보를 찾습니다. "
        "자치구 경계와 관계없이 선택한 반경 안에서 검색합니다. "
        "아래 반경·요금 유형·최소 주차면수 조건을 사용하며, "
        "사이드바 조건은 적용하지 않습니다."
    )

    # -------------------------------------------------
    # 이 탭 전용 검색 조건
    # -------------------------------------------------

    condition1, condition2, condition3 = st.columns(3)

    with condition1:
        nearby_radius = st.selectbox(
            "목적지 주변 탐색 반경",
            options=[300, 500, 1000, 1500, 2000],
            index=1,
            format_func=lambda value: f"{value:,}m",
            key="nearby_radius"
        )

    with condition2:
        nearby_fees = st.multiselect(
            "포함할 요금 유형",
            options=FEE_ORDER,
            default=FEE_ORDER,
            key="nearby_fees"
        )

    with condition3:
        nearby_min_spaces = st.number_input(
            "최소 주차면수 (면)",
            min_value=0,
            value=0,
            step=10,
            key="nearby_min_spaces"
        )

    # -------------------------------------------------
    # 목적지 선택 지도
    # -------------------------------------------------

    st.markdown("#### 1. 지도에서 목적지 선택")

    st.caption(
        "지도를 확대하거나 이동한 뒤 방문할 위치를 클릭하세요. "
        "다른 위치를 클릭하면 목적지가 변경됩니다."
    )

    destination = st.session_state.get("parking_destination")

    initial_center = (
        [destination["lat"], destination["lon"]]
        if destination is not None
        else [37.5665, 126.9780]
    )

    picker_map = folium.Map(
        location=initial_center,
        zoom_start=14 if destination is not None else 11,
        tiles="OpenStreetMap",
        control_scale=True
    )

    if destination is not None:
        folium.Marker(
            location=[destination["lat"], destination["lon"]],
            tooltip="선택한 목적지",
            icon=folium.Icon(color="red", icon="flag")
        ).add_to(picker_map)

    clicked_map = st_folium(
        picker_map,
        height=380,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="destination_picker"
    )

    clicked = (clicked_map or {}).get("last_clicked")

    if clicked is not None:
        new_destination = {
            "lat": round(float(clicked["lat"]), 6),
            "lon": round(float(clicked["lng"]), 6)
        }

        if new_destination != destination:
            st.session_state["parking_destination"] = new_destination
            st.rerun()

    # -------------------------------------------------
    # 검색과 결과
    # -------------------------------------------------

    if destination is None:
        st.info("위 지도에서 목적지를 클릭하면 주변 후보가 표시됩니다.")

    else:
        target_lat = destination["lat"]
        target_lon = destination["lon"]

        st.caption(
            f"선택한 목적지 좌표: "
            f"위도 {target_lat:.6f}, 경도 {target_lon:.6f}"
        )

        valid_locations = (
            seoul["위도"].between(-90, 90)
            & seoul["경도"].between(-180, 180)
            & seoul["위도"].ne(0)
            & seoul["경도"].ne(0)
        )

        candidates = seoul.loc[valid_locations].copy()

        candidates["목적지거리_m"] = distance_meters(
            target_lat,
            target_lon,
            candidates["위도"],
            candidates["경도"]
        )

        # 먼저 반경 안의 기록을 구한 뒤 요금·규모 조건 적용
        within_radius = candidates.loc[
            candidates["목적지거리_m"].le(nearby_radius)
        ].copy()

        nearby_results = within_radius.loc[
            within_radius["요금유형"].isin(nearby_fees)
            & np.isfinite(within_radius["규모_면"])
            & within_radius["규모_면"].ge(nearby_min_spaces)
        ].copy()

        nearby_results = nearby_results.sort_values(
            ["목적지거리_m", "원자료행"]
        )

        st.markdown("#### 2. 목적지 주변 검색 결과")

        st.markdown(
            f"**반경 {nearby_radius:,}m 내 좌표가 확인되는 수록 기록 "
            f"{len(within_radius):,}건 · "
            f"요금·규모 조건에 맞는 기록 {len(nearby_results):,}건**"
        )

        st.caption(
            "직선거리 기준이며 실제 도보거리·이동시간과 다릅니다. "
            "좌표가 없는 기록은 거리 검색에서 제외되고, "
            "규모 정보가 없는 기록은 최소 주차면수 0에서도 제외됩니다."
        )

        # 목적지와 반경은 검색 결과가 없어도 표시
        result_map = folium.Map(
            location=[target_lat, target_lon],
            zoom_start=15,
            tiles="OpenStreetMap",
            control_scale=True
        )

        folium.Circle(
            location=[target_lat, target_lon],
            radius=nearby_radius,
            color=BLUE,
            weight=2,
            fill=True,
            fill_opacity=0.06,
            tooltip=f"목적지 반경 {nearby_radius:,}m"
        ).add_to(result_map)

        folium.Marker(
            location=[target_lat, target_lon],
            tooltip="내 목적지",
            popup="지도에서 선택한 목적지",
            icon=folium.Icon(color="red", icon="flag")
        ).add_to(result_map)

        for _, parking in nearby_results.iterrows():
            popup_text = (
                f"<b>{html.escape(str(parking['주차장명']))}</b><br>"
                f"직선거리: {parking['목적지거리_m']:,.0f}m<br>"
                f"주차면수: {fmt_num(parking['규모_면'], '면')}<br>"
                f"요금 유형: {html.escape(str(parking['요금유형']))}<br>"
                f"주소: {html.escape(str(parking['주소']))}"
            )

            folium.CircleMarker(
                location=[parking["위도"], parking["경도"]],
                radius=7,
                color=FEE_COLORS[parking["요금유형"]],
                fill=True,
                fill_color=FEE_COLORS[parking["요금유형"]],
                fill_opacity=0.85,
                tooltip=str(parking["주차장명"]),
                popup=folium.Popup(popup_text, max_width=320)
            ).add_to(result_map)

        # 탐색 반경 전체가 보이도록 지도 범위 조정
        latitude_margin = nearby_radius / 111_000
        longitude_margin = nearby_radius / (
            111_000 * max(
                abs(np.cos(np.radians(target_lat))),
                0.01
            )
        )

        result_map.fit_bounds(
            [
                [
                    max(-90, target_lat - latitude_margin),
                    max(-180, target_lon - longitude_margin)
                ],
                [
                    min(90, target_lat + latitude_margin),
                    min(180, target_lon + longitude_margin)
                ]
            ]
        )

        st_folium(
            result_map,
            height=460,
            use_container_width=True,
            returned_objects=[],
            key="nearby_result_map"
        )

        st.caption(
            "빨간 깃발은 목적지입니다. "
            "주차장 색상: 유료 파랑 · 무료 청록 · 혼합 노랑 · 기타·미상 회색. "
            "같은 좌표의 기록은 겹칠 수 있습니다."
        )

        if not nearby_fees:
            st.info("요금 유형을 하나 이상 선택해 주세요.")

        elif nearby_results.empty:
            st.info(
                "이 범위에서 조건에 맞는 수록 기록이 없습니다. "
                "탐색 반경을 넓히거나 요금 유형·최소 주차면수 조건을 "
                "조정해 보세요. 실제 주변에 주차장이 없다는 뜻은 아닙니다."
            )

        else:
            # -----------------------------------------
            # 가까운 후보와 규모가 큰 후보
            # -----------------------------------------

            nearest = nearby_results.iloc[0]

            largest = nearby_results.sort_values(
                ["규모_면", "목적지거리_m", "원자료행"],
                ascending=[False, True, True]
            ).iloc[0]

            nearest_col, largest_col = st.columns(2)

            with nearest_col:
                st.markdown("##### 가장 가까운 후보")
                st.markdown(
                    f"**{html.escape(str(nearest['주차장명']))}**"
                )
                st.write(
                    f"직선거리 {nearest['목적지거리_m']:,.0f}m · "
                    f"{fmt_num(nearest['규모_면'], '면')} · "
                    f"{nearest['요금유형']}"
                )

            with largest_col:
                st.markdown("##### 규모가 가장 큰 후보")
                st.markdown(
                    f"**{html.escape(str(largest['주차장명']))}**"
                )
                st.write(
                    f"{fmt_num(largest['규모_면'], '면')} · "
                    f"직선거리 {largest['목적지거리_m']:,.0f}m · "
                    f"{largest['요금유형']}"
                )

            st.caption(
                "현재 검색 결과 안에서 선정한 후보입니다. "
                "최대 규모가 같으면 더 가까운 기록을 먼저 표시합니다."
            )

            if nearest["원자료행"] == largest["원자료행"]:
                insight(
                    "현재 조건에서는 가장 가까운 후보와 "
                    "규모가 가장 큰 후보가 같은 기록입니다."
                )

            else:
                extra_distance = (
                    largest["목적지거리_m"]
                    - nearest["목적지거리_m"]
                )

                extra_spaces = (
                    largest["규모_면"]
                    - nearest["규모_면"]
                )

                insight(
                    f"가장 큰 후보는 가장 가까운 후보보다 "
                    f"직선거리로 약 {extra_distance:,.0f}m 더 멀고, "
                    f"등록 주차면수는 {fmt_num(extra_spaces, '면')} 많습니다."
                )

            # -----------------------------------------
            # 거리–규모 비교
            # -----------------------------------------

            st.markdown("#### 3. 목적지 거리와 주차장 규모 비교")

            st.caption(
                "왼쪽일수록 목적지에 가깝고, 위쪽일수록 주차면수가 많습니다. "
                "거리와 규모 중 무엇을 우선할지 비교해 보세요. "
                "주차면수가 많다는 사실이 빈자리가 많다는 뜻은 아닙니다."
            )

            distance_fig = px.scatter(
                nearby_results,
                x="목적지거리_m",
                y="규모_면",
                color="요금유형",
                hover_name="주차장명",
                custom_data=["주소", "원자료행", "요금유형"],
                color_discrete_map=FEE_COLORS,
                category_orders={"요금유형": FEE_ORDER},
                labels={
                    "목적지거리_m": "목적지까지 직선거리 (m)",
                    "규모_면": "주차면수 (면)",
                    "요금유형": "요금 유형"
                }
            )

            style(distance_fig, 420)

            distance_fig.update_traces(
                marker=dict(
                    size=12,
                    opacity=0.85,
                    line=dict(color="white", width=1)
                ),
                hovertemplate=(
                    "<b>%{hovertext}</b><br>"
                    "직선거리: %{x:,.0f}m<br>"
                    "주차면수: %{y:,.0f}면<br>"
                    "요금 유형: %{customdata[2]}<br>"
                    "%{customdata[0]}<br>"
                    "원자료 %{customdata[1]}행"
                    "<extra></extra>"
                )
            )

            distance_fig.update_xaxes(
                range=[0, nearby_radius * 1.05],
                showgrid=True,
                gridcolor="#E8EDF2"
            )

            distance_fig.update_yaxes(rangemode="tozero")

            show(distance_fig, "nearby_distance_size")

            # -----------------------------------------
            # 정렬 가능한 목록과 다운로드
            # -----------------------------------------

            st.markdown("#### 4. 후보 목록과 다운로드")

            nearby_sort = st.radio(
                "후보 정렬 기준",
                ["가까운 순", "규모가 큰 순"],
                horizontal=True,
                key="nearby_sort"
            )

            if nearby_sort == "규모가 큰 순":
                ordered_results = nearby_results.sort_values(
                    ["규모_면", "목적지거리_m", "원자료행"],
                    ascending=[False, True, True]
                )
            else:
                ordered_results = nearby_results.sort_values(
                    ["목적지거리_m", "원자료행"]
                )

            nearby_table = ordered_results[
                [
                    "주차장명",
                    "자치구",
                    "목적지거리_m",
                    "규모_면",
                    "요금유형",
                    "주소",
                    "원자료행"
                ]
            ].rename(
                columns={
                    "목적지거리_m": "직선거리 (m)",
                    "규모_면": "주차면수 (면)",
                    "요금유형": "요금 유형",
                    "원자료행": "원자료 행"
                }
            )

            st.dataframe(
                nearby_table,
                hide_index=True,
                width="stretch",
                column_config={
                    "직선거리 (m)": st.column_config.NumberColumn(
                        format="%.0f"
                    )
                }
            )

            download_table = nearby_table.copy()
            download_table["목적지 위도"] = target_lat
            download_table["목적지 경도"] = target_lon
            download_table["탐색 반경 (m)"] = nearby_radius

            st.download_button(
                "목적지 주변 검색 결과 CSV 다운로드",
                data=download_table.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="destination_parking_candidates.csv",
                mime="text/csv",
                key="nearby_download"
            )

        st.caption(
            "수록 자료의 위치·규모·요금 유형을 이용한 후보 탐색입니다. "
            "직선거리는 실제 보행 경로를 반영하지 않으며, "
            "빈자리·운영시간·이용 제한·실제 요금은 방문 전 "
            "운영기관 안내를 확인해 주세요."
        )


# =========================================================
# 5. 자치구별 주차 현황
# =========================================================
with tab2:
    st.markdown("### 주차 현황 추가 점검 후보")

    st.write(
        "자동차 수와 지역 면적을 고려했을 때 "
        "주차면수가 상대적으로 적은 자치구를 확인합니다. "
        "지자체가 추가 조사 대상을 검토하기 위한 기초 비교입니다."
    )

    # 서울 25개 자치구의 중앙값
    review_rate_median = parking_area["확보율"].median()
    review_density_median = parking_area["면적당주차면수"].median()

    # 두 지표가 모두 중앙값보다 낮은 자치구
    review_candidates = parking_area.loc[
        parking_area["확보율"].lt(review_rate_median)
        & parking_area["면적당주차면수"].lt(review_density_median),
        ["자치구", "확보율", "면적당주차면수"]
    ].copy()

    review_candidates = review_candidates.sort_values("자치구")

    st.markdown(
        "**① 주차장 확보율(%)** — 등록 자동차 100대당 주차면수가 "
        "몇 면인지 나타냅니다. 예를 들어 150%는 자동차 100대당 "
        "주차면수 150면이라는 뜻입니다."
    )

    st.markdown(
        "**② 면적당 주차면수(면/㎢)** — 자치구 면적 1㎢당 "
        "주차면수가 몇 면인지 나타냅니다. "
        "지역 크기를 고려한 주차 공간의 밀도입니다."
    )

    st.caption(
        "두 지표 모두 공영·민영·건축물 부설주차장 등을 포함한 "
        "공식 통계의 주차면수를 사용합니다. "
        "실시간 빈자리 수를 뜻하지 않습니다. "
        "중앙값은 25개 구의 값을 작은 순서대로 나열했을 때 "
        "가운데인 13번째 값입니다."
    )

    review_c1, review_c2, review_c3 = st.columns(3)

    review_c1.metric(
        "두 지표 모두 중앙값 미만",
        f"{len(review_candidates)}개 구"
    )

    review_c2.metric(
        "확보율 중앙값",
        f"{review_rate_median:.1f}%"
    )
    review_c2.caption("등록 자동차 100대당 주차면수")

    review_c3.metric(
        "면적당 주차면수 중앙값",
        f"{review_density_median:,.0f}"
    )
    review_c3.caption("단위: 면/㎢ · 소수점 반올림")

    st.markdown(
        "#### 두 지표가 모두 중앙값 미만인 자치구 — 추가 점검 후보"
    )

    if review_candidates.empty:
        st.info("두 지표가 모두 중앙값보다 낮은 자치구가 없습니다.")

    else:
        review_table = review_candidates.rename(
            columns={
                "확보율": "주차장 확보율 (%)",
                "면적당주차면수": "1㎢당 주차면수 (면/㎢)"
            }
        )

        st.dataframe(
            review_table,
            hide_index=True,
            width="stretch",
            column_config={
                "주차장 확보율 (%)": st.column_config.NumberColumn(
                    format="%.1f"
                ),
                "1㎢당 주차면수 (면/㎢)": st.column_config.NumberColumn(
                    format="%.1f"
                )
            }
        )

        st.caption("자치구 이름순으로 표시했습니다.")

        insight(
            "두 지표가 모두 자치구 중앙값보다 낮은 "
            f"추가 점검 후보는 {len(review_candidates)}개 구입니다."
        )

    # 왼쪽에서 선택한 분석 자치구의 상대적 위치
    review_selected = parking_area.loc[
        parking_area["자치구"].eq(selected_district)
    ]

    if not review_selected.empty:
        review_row = review_selected.iloc[0]

        review_rate_low = review_row["확보율"] < review_rate_median
        review_density_low = (
            review_row["면적당주차면수"] < review_density_median
        )

        if review_rate_low and review_density_low:
            review_message = (
                "두 지표 모두 중앙값 미만으로, 추가 점검 후보에 포함됩니다."
            )
        elif review_rate_low:
            review_message = (
                "확보율은 중앙값 미만, 면적당 주차면수는 중앙값 이상입니다."
            )
        elif review_density_low:
            review_message = (
                "확보율은 중앙값 이상, 면적당 주차면수는 중앙값 미만입니다."
            )
        else:
            review_message = "두 지표 모두 자치구 중앙값 이상입니다."

        insight(
            f"{selected_district}의 확보율은 "
            f"{review_row['확보율']:.1f}%, "
            f"1㎢당 주차면수는 "
            f"{review_row['면적당주차면수']:,.1f}면/㎢입니다. "
            + review_message
        )

    st.markdown(
        "**지자체 활용:** 후보 구의 동별 주차시설 분포·"
        "야간 이용률·주차 민원을 추가 조사할 때 참고할 수 있습니다."
    )

    st.caption(
        "중앙값에 따른 상대적 비교이며, "
        "주차 부족이나 신설 우선순위를 확정한 결과는 아닙니다."
    )

    st.divider()

    st.markdown("### 서울 자치구별 주차 현황 — 자동차등록대수·주차면수·지역 면적 비교")
    st.caption("전체 주차면수에 더해 자동차등록대수와 자치구 면적을 함께 살펴봅니다. 2025년 공식 통계의 주차면수는 공영·민영·건축물 부설주차장 등을 포함하며, 실제 빈자리나 방문객이 이용할 수 있는 면수를 뜻하지 않습니다.")
    s1, s2, s3 = st.columns(3)
    s1.metric(f"{selected_district} 자동차등록대수", fmt_num(stats_row["자동차등록대수"], "대", 0))
    s2.metric("전체 주차면수 · 공식 통계", fmt_num(stats_row["통계주차면수"], "면", 0))
    s3.metric("주차장 확보율", fmt_num(stats_row["확보율"], "%", 1))
    st.caption(f"확보율 {stats_row['확보율']:.1f}%는 등록 자동차 100대당 통계상 주차면수가 약 {stats_row['확보율']:.1f}면이라는 뜻입니다.")

    st.markdown("#### 자동차등록대수와 전체 주차면수의 관계")
    st.caption("주차면수가 많은 구는 등록 자동차도 많을 수 있습니다. 두 값의 관계를 살펴보고, 자동차등록대수가 비슷한 두 구의 주차면수 차이를 확인합니다.")
    others = parking_stats.loc[parking_stats["자치구"].ne(selected_district)].copy()
    others["자동차수차이"] = (others["자동차등록대수"] - stats_row["자동차등록대수"]).abs()
    closest = others.sort_values(["자동차수차이", "자치구"]).iloc[0]
    comparison_district = closest["자치구"]
    scatter_data = parking_stats.copy()
    scatter_data["비교 구분"] = "다른 자치구"
    scatter_data.loc[scatter_data["자치구"].eq(selected_district), "비교 구분"] = "선택한 자치구"
    scatter_data.loc[scatter_data["자치구"].eq(comparison_district), "비교 구분"] = "자동차등록대수가 가까운 구"
    order = ["다른 자치구", "선택한 자치구", "자동차등록대수가 가까운 구"]
    scatter_data["표시 이름"] = np.where(scatter_data["비교 구분"].eq("다른 자치구"), "", scatter_data["자치구"])
    scatter = px.scatter(
        scatter_data, x="자동차등록대수", y="통계주차면수", color="비교 구분", text="표시 이름",
        custom_data=["자치구", "확보율"], category_orders={"비교 구분": order},
        color_discrete_map={order[0]: "#AAB7C4", order[1]: TEAL, order[2]: "#8B5FBF"},
        labels={"자동차등록대수": "자동차등록대수 (대)", "통계주차면수": "전체 주차면수 · 공식 통계 (면)"}
    )
    style(scatter, 540)
    scatter.update_traces(marker=dict(size=10, opacity=.7, line=dict(color="white", width=1)),
        textposition="top center", hovertemplate="%{customdata[0]}<br>자동차등록대수: %{x:,.0f}대<br>전체 주차면수: %{y:,.0f}면<br>확보율: %{customdata[1]:.1f}%<extra></extra>")
    for label, color, symbol, position in [(order[1], TEAL, "circle", "top center"), (order[2], "#8B5FBF", "diamond", "bottom center")]:
        scatter.update_traces(selector=dict(name=label), marker=dict(size=16, opacity=1, symbol=symbol), textposition=position, textfont=dict(size=14, color=color))
    x = parking_stats["자동차등록대수"].to_numpy(dtype=float)
    y = parking_stats["통계주차면수"].to_numpy(dtype=float)
    r_squared = np.nan
    if np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        predicted = slope * x + intercept
        ss_total = np.sum((y - y.mean()) ** 2)
        if ss_total > 0:
            r_squared = 1 - np.sum((y - predicted) ** 2) / ss_total
        line_x = np.linspace(x.min(), x.max(), 100)
        scatter.add_trace(go.Scatter(x=line_x, y=slope * line_x + intercept, mode="lines", name="전체 자치구 회귀선",
            line=dict(color=ORANGE, dash="dash", width=2),
            hovertemplate="회귀선<br>자동차등록대수: %{x:,.0f}대<br>추정 주차면수: %{y:,.0f}면<extra></extra>"))
        scatter.data = (scatter.data[-1],) + scatter.data[:-1]
    scatter.update_xaxes(rangemode="tozero", tickformat=",", showgrid=True, gridcolor="#E8EDF2")
    scatter.update_yaxes(rangemode="tozero", tickformat=",")
    scatter.update_layout(legend=dict(title="", orientation="h", yanchor="bottom", y=1.02), margin=dict(l=20, r=30, t=85, b=40))
    show(scatter, "official_cars_spaces_scatter")
    st.caption("점 하나는 자치구 하나입니다. 오른쪽일수록 등록 자동차가 많고, 위쪽일수록 주차면수가 많습니다. 청록색은 선택한 구, 보라색은 자동차등록대수가 가장 가까운 구입니다.")
    if np.isfinite(r_squared):
        st.markdown(f"**R² = {r_squared:.3f} · 25개 자치구 기준**")
    difference = stats_row["통계주차면수"] - closest["통계주차면수"]
    difference_text = "주차면수는 두 구가 같습니다." if difference == 0 else f"주차면수는 {selected_district}가 {abs(difference):,.0f}면 {'많습니다' if difference > 0 else '적습니다'}."
    insight(f"{selected_district}와 {comparison_district}의 자동차등록대수 차이는 {closest['자동차수차이']:,.0f}대입니다. {difference_text} 등록 자동차 100대당 주차면수는 각각 {stats_row['확보율']:.1f}면과 {closest['확보율']:.1f}면입니다.")
    with st.expander("R²와 비교 기준 설명"):
        if np.isfinite(r_squared):
            st.write(f"R²는 {r_squared:.3f}로, 이 자료에서 자치구별 주차면수 변동의 약 {r_squared * 100:.1f}%가 자동차등록대수를 이용한 선형회귀 모형으로 설명됩니다. 인과관계나 새로운 자료의 예측 정확도를 뜻하지 않습니다.")
        st.write("보라색 비교 대상은 자동차등록대수 차이가 가장 작은 다른 구입니다. 차이가 같으면 자치구 이름순으로 선택합니다. 면적·인구·토지 이용 등 다른 조건을 통제한 비교는 아닙니다.")
        st.write("주황색 파선은 절편을 포함한 전체 25개 구의 선형회귀선입니다. 적정 주차면수나 주차 공간의 부족 여부를 판단하는 기준이 아닙니다. 자동차등록대수는 방문·통과 차량 수와 다릅니다.")

    st.markdown("#### 자치구별 전체 주차면수와 1㎢당 주차면수 비교")
    st.caption("자치구마다 면적이 다르므로 전체 주차면수와 공간적 밀도를 구분해 비교합니다. 왼쪽은 전체 주차면수, 오른쪽은 이를 자치구 면적으로 나눈 값입니다. 두 그래프는 전체 주차면수가 많은 순서로 자치구를 동일하게 배치했습니다.")
    area_plot = parking_area.sort_values(["통계주차면수", "자치구"], ascending=[False, True]).copy()
    area_plot["총량순위"] = area_plot["통계주차면수"].rank(method="min", ascending=False).astype(int)
    area_plot["밀도순위"] = area_plot["면적당주차면수"].rank(method="min", ascending=False).astype(int)
    gu_order = area_plot["자치구"].tolist()
    total_col, density_col = st.columns(2)
    for column, title, value_col, axis_title, key in [
        (total_col, "전체 주차면수", "통계주차면수", "주차면수 (면)", "area_total_spaces"),
        (density_col, "1㎢당 주차면수", "면적당주차면수", "면적당 주차면수 (면/㎢)", "area_density_spaces")
    ]:
        with column:
            st.markdown(f"##### {title}")
            fig = px.bar(area_plot, x=value_col, y="자치구", orientation="h", custom_data=["면적_km2", "통계주차면수", "면적당주차면수"])
            style(fig, 800)
            fig.update_traces(marker_color=[TEAL if gu == selected_district else NAVY for gu in gu_order],
                texttemplate="%{x:,.0f}" if value_col == "통계주차면수" else "%{x:,.1f}", textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>면적: %{customdata[0]:.2f}㎢<br>전체 주차면수: %{customdata[1]:,.0f}면<br>1㎢당 주차면수: %{customdata[2]:,.1f}면/㎢<extra></extra>")
            fig.update_xaxes(title_text=axis_title, range=[0, max(1, area_plot[value_col].max() * 1.3)], tickformat=",", showgrid=True, gridcolor="#E8EDF2")
            fig.update_yaxes(title_text="", categoryorder="array", categoryarray=gu_order, autorange="reversed", showgrid=False)
            show(fig, key)
    st.caption("청록색은 선택한 자치구입니다. 두 그래프는 단위와 가로축 범위가 달라 서로의 막대 길이를 직접 비교하지 않습니다.")
    area_row = area_plot.set_index("자치구").loc[selected_district]
    total_rank, density_rank = int(area_row["총량순위"]), int(area_row["밀도순위"])
    gap = total_rank - density_rank
    rank_text = "두 기준의 순위가 같습니다." if gap == 0 else f"총량 기준보다 면적당 기준의 순위가 {abs(gap)}계단 {'높습니다' if gap > 0 else '낮습니다'}."
    insight(f"{selected_district}의 전체 주차면수는 {area_row['통계주차면수']:,.0f}면으로 25개 구 중 {total_rank}위입니다. 면적 {area_row['면적_km2']:.2f}㎢를 고려하면 1㎢당 {area_row['면적당주차면수']:,.1f}면으로 {density_rank}위입니다. {rank_text}")
    with st.expander("계산 기준과 해석의 한계"):
        st.write("1㎢당 주차면수 = 공식 통계의 전체 주차면수 ÷ 자치구 면적입니다. 시설 개수가 아니라 주차 칸 수의 밀도입니다. 순위는 반올림 전 값으로 계산하며 같은 값은 공동 순위입니다. 순위 차이는 시간에 따른 변화가 아닙니다.")
        st.write("행정구역 전체 면적을 사용하므로 산·하천 등 토지 구성과 구 내부의 위치 차이를 보정하지 않았습니다. 주차면수에는 이용 대상이 제한된 부설주차장도 포함되므로 밀도가 높다고 접근성이 좋거나 주차 공간이 충분하다고 판단할 수 없습니다.")

    st.divider()
    st.markdown(
        f"#### {selected_district}·{comparison_district} 주차 현황 비교"
    )
    st.caption(f"앞에서 비교한 {selected_district}와 {comparison_district}를 같은 표에서 살펴봅니다. 위쪽 세 항목은 지역 전체의 공식 통계, 아래쪽 세 항목은 CSV에 수록된 공영주차장의 특성입니다.")
    pair_table = pd.DataFrame({"자료 기준": ["2025년 공식 통계"] * 3 + ["공영주차장 CSV"] * 3,
        "비교 항목": ["자동차등록대수", "전체 주차면수", "주차장 확보율", "주차장 등록 건수", "주차장 규모 중앙값", "요금 유형 구성"]})
    for gu in [selected_district, comparison_district]:
        row = district_linked.set_index("자치구").loc[gu]
        records = seoul.loc[seoul["자치구"].eq(gu)]
        counts = records["요금유형"].value_counts().reindex(FEE_ORDER, fill_value=0)
        fee_text = "수록 기록 없음" if records.empty else " / ".join(f"{fee} {counts[fee]:,}건 ({counts[fee] / len(records) * 100:.1f}%)" for fee in FEE_ORDER if counts[fee] > 0)
        pair_table[gu] = [fmt_num(row["자동차등록대수"], "대", 0), fmt_num(row["통계주차면수"], "면", 0), fmt_num(row["확보율"], "%", 1),
            "수록 기록 없음" if records.empty else fmt_num(row["데이터건수"], "건", 0), fmt_num(row["중앙주차면"], "면", 1), fee_text]
    st.dataframe(pair_table, hide_index=True, width="stretch")
    st.caption("자동차등록대수 외 다른 조건까지 같은 두 구는 아닙니다. 공영주차장 지표는 각 구의 전체 수록 기록 기준으로 검색 필터를 적용하지 않습니다. 두 자료의 집계 범위·시점이 달라 공영주차장 비중이나 부족분을 계산한 것은 아닙니다.")
    note(f"{selected_district}의 개별 공영주차장은 ‘공영주차장 특성’에서 규모·요금 구성을 살펴본 뒤, ‘공영주차장 찾기’에서 조건에 맞는 위치와 목록을 확인하세요.")

    with st.expander("추가 비교: 확보율·주차면수 밀도·공영주차장 등록 규모"):
        st.caption("오른쪽일수록 확보율이 높고, 위쪽일수록 주차면수 밀도가 높습니다. 원의 면적은 CSV에 수록된 공영주차면수 합계에 비례합니다. 점선은 공식 통계 25개 자치구의 중앙값입니다.")
        quad_df = district_linked.copy()
        bubbles = quad_df.loc[quad_df["총주차면"].gt(0)]
        if bubbles.empty:
            st.info("원으로 표시할 유효한 공영주차면수 합계가 없습니다.")
        else:
            fig = go.Figure()
            size_ref = 2 * bubbles["총주차면"].max() / 44 ** 2
            for selected, label, color in [(False, "다른 자치구", "#9EB0C2"), (True, "선택한 자치구", TEAL)]:
                sub = bubbles.loc[bubbles["자치구"].eq(selected_district).eq(selected)]
                if sub.empty:
                    continue
                fig.add_trace(go.Scatter(x=sub["확보율"], y=sub["면적당주차면수"],
                    mode="markers+text" if selected else "markers", name=label,
                    text=sub["자치구"] if selected else None, textposition="top center",
                    customdata=sub[["자치구", "총주차면", "면적_km2"]].to_numpy(),
                    marker=dict(size=sub["총주차면"], sizemode="area", sizeref=size_ref, color=color,
                        opacity=.9 if selected else .65, line=dict(color=NAVY if selected else "white", width=2 if selected else 1)),
                    hovertemplate="%{customdata[0]}<br>확보율: %{x:.1f}%<br>밀도: %{y:,.1f}면/㎢<br>CSV 수록 공영주차면수 합계: %{customdata[1]:,.0f}면<br>면적: %{customdata[2]:.2f}㎢<extra></extra>"))
            style(fig, 500)
            fig.add_vline(x=quad_df["확보율"].median(), line_dash="dash", line_color=ORANGE, annotation_text="확보율 중앙값", annotation_position="top right")
            fig.add_hline(y=quad_df["면적당주차면수"].median(), line_dash="dash", line_color=BLUE, annotation_text="밀도 중앙값", annotation_position="top left")
            fig.update_xaxes(title_text="주차장 확보율 (%)", showgrid=True, gridcolor="#E8EDF2")
            fig.update_yaxes(title_text="1㎢당 주차면수 (면/㎢)")
            fig.update_layout(legend=dict(title="", orientation="h", y=1.08))
            show(fig, "quadrant_parking_bubble")
        for mask, message in [(quad_df["총주차면"].isna(), "합계 정보가 없어 표시하지 않은 구"), (quad_df["총주차면"].eq(0), "수록 주차면수 합계가 0면이어서 원으로 표시하지 않은 구")]:
            names = quad_df.loc[mask, "자치구"].tolist()
            if names:
                st.caption(message + ": " + ", ".join(names))
        st.caption("중앙값은 상대적 위치를 구분하는 기준이며 충분함의 기준이 아닙니다. 두 축은 전체 주차면수를 공통 분자로 사용합니다. 원의 크기는 실제 전체 공영주차장 규모를 확정한 값이 아닙니다.")
    with st.expander("2025년 자치구별 공식 통계·면적 자료 보기"):
        st.dataframe(parking_area.rename(columns={"자동차등록대수": "자동차등록대수 (대)", "통계주차면수": "전체 주차면수 (면)", "확보율": "주차장 확보율 (%)", "면적_km2": "면적 (㎢)", "면적당주차면수": "1㎢당 주차면수 (면/㎢)"}), hide_index=True, width="stretch")

# =========================================================
# 6. 공영주차장 특성
# =========================================================
with tab3:
    st.markdown(f"### {selected_district} 공영주차장 기록의 특성")
    st.caption("지역 전체 통계에서 더 나아가, CSV에 수록된 공영주차장의 규모와 요금 유형을 살펴봅니다. 선택한 구의 전체 수록 기록 기준이며, 사이드바 검색 조건은 적용하지 않습니다.")
    if view.empty:
        st.info("선택한 구의 공영주차장 수록 기록이 없습니다. 실제 시설이 없다는 뜻은 아닙니다.")
    else:
        for column, (label, col, unit, digits) in zip(st.columns(4), metric_specs):
            column.metric(label, fmt_num(summary_row[col], unit, digits))
            ratio = safe_ratio(summary_row[col], city_means[col])
            caption_label = "자치구별 중앙값 평균 대비" if col == "중앙주차면" else "자치구별 무료 비율 평균 대비" if col == "무료비율" else "자치구 평균 대비"
            column.caption(f"{caption_label} {fmt_num(ratio, '배', 2)}")
        st.caption("주차장 등록 건수는 원자료의 행 수입니다. 아래 총 주차면수는 공영주차장 수록 기록의 합계이며, 첫 번째 탭의 전체 주차면수와 집계 범위·기준 시점이 다릅니다.")
        left, right = st.columns([1.05, 1])
        with left:
            st.markdown("#### 요금 유형 구성")
            st.caption("수록 주차장이 어떤 요금 유형으로 구성되어 있는지 확인합니다. 조각의 크기는 주차면수가 아닌 등록 건수의 비율입니다.")
            counts = view["요금유형"].value_counts().reindex(FEE_ORDER, fill_value=0).rename_axis("요금유형").reset_index(name="건수")
            counts = counts.loc[counts["건수"].gt(0)]
            fig = px.pie(counts, names="요금유형", values="건수", color="요금유형", hole=.68, color_discrete_map=FEE_COLORS, category_orders={"요금유형": FEE_ORDER})
            style(fig, 380)
            fig.update_traces(textposition="outside", textinfo="label+percent", sort=False, marker=dict(line=dict(color="white", width=3)), hovertemplate="%{label}<br>주차장 등록 건수: %{value:,.0f}건<br>비율: %{percent:.1%}<extra></extra>")
            fig.update_layout(showlegend=False, annotations=[dict(text=f"<b>{len(view):,}</b><br>주차장 등록 건수", x=.5, y=.5, showarrow=False, font=dict(size=17, color=NAVY))])
            show(fig, "district_fee_donut")
            largest_count = counts["건수"].max()
            largest_names = "·".join(counts.loc[counts["건수"].eq(largest_count), "요금유형"])
            insight(f"수록 기록에서는 {largest_names} 유형이 가장 많으며, {'각각 ' if counts['건수'].eq(largest_count).sum() > 1 else ''}{largest_count:,}건입니다.")
        with right:
            st.markdown("#### 주차장 규모 분포")
            st.caption("대표적인 규모와 기록 사이의 차이를 확인합니다. 중앙값·평균을 함께 보고, 일부 큰 기록이 있는지도 살펴봅니다.")
            sizes = view["규모_면"].dropna()
            if sizes.empty:
                st.info("유효한 주차면수 정보가 없습니다.")
            else:
                q1, q3 = sizes.quantile(.25), sizes.quantile(.75)
                median, mean = sizes.median(), sizes.mean()
                lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
                inside = sizes.loc[sizes.between(lower, upper)]
                outliers = sizes.loc[~sizes.between(lower, upper)]
                fig = go.Figure(go.Box(q1=[q1], median=[median], q3=[q3], lowerfence=[inside.min()], upperfence=[inside.max()],
                    mean=[mean], y=[0], orientation="h", boxmean=True, boxpoints=False,
                    fillcolor="rgba(32,59,96,.35)", line_color=NAVY, name=selected_district, hoverinfo="skip"))
                if not outliers.empty:
                    fig.add_trace(go.Scatter(x=outliers.tolist(), y=[0] * len(outliers), mode="markers", marker=dict(size=8, color=TEAL), showlegend=False, hovertemplate="%{x:,.0f}면<extra></extra>"))
                style(fig, 320)
                fig.add_vline(x=lower, line_dash="dash", line_color=ORANGE, annotation_text="하한 경계", annotation_position="top right")
                fig.add_vline(x=upper, line_dash="dash", line_color=ORANGE, annotation_text="상한 경계", annotation_position="top left")
                axis_min, axis_max = min(sizes.min(), lower), max(sizes.max(), upper)
                padding = max((axis_max - axis_min) * .1, 5)
                fig.update_xaxes(title_text="주차면수 (면)", range=[axis_min - padding, axis_max + padding], showgrid=True, gridcolor="#E8EDF2")
                fig.update_yaxes(showticklabels=False, showgrid=False, range=[-.6, .6])
                fig.update_layout(showlegend=False)
                show(fig, "district_box")
                st.markdown(f"**최솟값:** {fmt_num(sizes.min(), '면')} · **중앙값:** {fmt_num(median, '면', 1)} · **평균:** {fmt_num(mean, '면', 1)} · **최댓값:** {fmt_num(sizes.max(), '면')}")
                insight(f"규모 정보가 있는 {len(sizes):,}건의 중앙값은 {median:,.1f}면이며, 중간 50% 구간은 약 {q1:,.1f}~{q3:,.1f}면입니다.")
                st.caption(f"상자: 중간 50% · 실선: 중앙값 · 점선: 평균. 주황색 파선은 이상치 판단 경계({lower:.1f}~{upper:.1f}면)이며, 경계 밖의 값도 오류로 단정하지 않습니다.")
                if len(sizes) < len(view):
                    st.caption(f"규모 정보가 없는 {len(view) - len(sizes):,}건은 분포 계산에서 제외했습니다.")
        st.divider()

        d_col1, d_col2 = st.columns(2)

        with d_col1:
            st.markdown("##### 주차장 유형별 총 주차면수")
            st.caption(
                "어떤 유형에 주차면수가 많이 수록되어 있는지 봅니다. "
                "막대 높이는 시설 개수가 아닌 주차면수 합계입니다."
            )

            if "주차장유형" not in view.columns:
                st.info("주차장유형 열이 없습니다.")

            else:
                types = view.copy()

                names = (
                    types["주차장유형"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                )

                types["유형"] = names.replace("", "미상")

                grouped = (
                    types
                    .groupby("유형", as_index=False)
                    .agg(
                        등록건수=("주차장명", "size"),
                        규모유효건수=("규모_면", "count"),
                        총면수=(
                            "규모_면",
                            lambda values: values.sum(min_count=1)
                        )
                    )
                    .sort_values("총면수", ascending=False)
                )

                plotted = grouped.dropna(subset=["총면수"])

                if plotted.empty:
                    st.info(
                        "유형별로 합산할 유효한 주차면수 정보가 없습니다."
                    )

                else:
                    fig = px.bar(
                        plotted,
                        x="유형",
                        y="총면수",
                        text="총면수",
                        custom_data=["등록건수", "규모유효건수"],
                        labels={
                            "유형": "주차장 유형",
                            "총면수": "총 주차면수 (면)"
                        }
                    )

                    style(fig, 360)

                    fig.update_traces(
                        marker_color=BLUE,
                        texttemplate="%{text:,.0f}면",
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate=(
                            "%{x}<br>"
                            "총 주차면수: %{y:,.0f}면<br>"
                            "주차장 등록 건수: %{customdata[0]:,.0f}건<br>"
                            "규모 유효 기록: %{customdata[1]:,.0f}건"
                            "<extra></extra>"
                        )
                    )

                    fig.update_yaxes(
                        range=[
                            0,
                            max(10, plotted["총면수"].max() * 1.25)
                        ]
                    )

                    show(fig, "district_parking_type_bar")

                st.caption(
                    f"전체 {len(view):,}건 중 유형이 기재된 기록은 "
                    f"{names.ne('').sum():,}건입니다. "
                    "빈 유형은 ‘미상’으로 묶었습니다."
                )

                if types["규모_면"].isna().any():
                    st.caption(
                        f"규모 정보가 없는 "
                        f"{types['규모_면'].isna().sum():,}건은 "
                        "면수 합계에서 제외했습니다. "
                        "유형 전체의 규모 정보가 없으면 "
                        "막대를 표시하지 않습니다."
                    )

        with d_col2:
            st.markdown("##### 같은 기본시간의 주차기본요금 비교")
            st.caption(
                "같은 기본시간의 등록 기본요금을 비교합니다. "
                "막대 높이는 기록 수, 색상은 요금 유형입니다. "
                "기본시간 선택은 이 그래프에만 적용됩니다."
            )

            time_col = detect_col(
                view,
                ["주차기본시간", "기본주차시간", "기본시간"]
            )

            fee_col = detect_col(
                view,
                ["주차기본요금", "기본주차요금", "기본요금"]
            )

            if time_col is None or fee_col is None:
                st.info(
                    "기본시간과 기본요금 열이 모두 있어야 비교할 수 있습니다."
                )

            else:
                fees = view.copy()

                fees["기본시간_분"] = clean_number(fees[time_col])
                fees["기본요금_원"] = clean_number(fees[fee_col])

                valid = fees.loc[
                    np.isfinite(fees["기본시간_분"])
                    & fees["기본시간_분"].gt(0)
                    & np.isfinite(fees["기본요금_원"])
                    & fees["기본요금_원"].ge(0)
                ].copy()

                if valid.empty:
                    st.info(
                        "양수인 기본시간과 0원 이상의 기본요금이 "
                        "함께 기록된 자료가 없습니다."
                    )

                else:
                    times = sorted(
                        valid["기본시간_분"].unique().tolist()
                    )

                    if (
                        st.session_state.get("base_fee_time_selection")
                        not in times
                    ):
                        st.session_state["base_fee_time_selection"] = times[0]

                    base_time = st.selectbox(
                        "비교할 주차기본시간",
                        times,
                        format_func=lambda value: fmt_num(value, "분"),
                        key="base_fee_time_selection"
                    )

                    same = valid.loc[
                        valid["기본시간_분"].eq(base_time)
                    ]

                    grouped = (
                        same
                        .groupby(
                            ["기본요금_원", "요금유형"],
                            as_index=False
                        )
                        .size()
                        .rename(columns={"size": "건수"})
                        .sort_values("기본요금_원")
                    )

                    grouped["요금_라벨"] = grouped["기본요금_원"].map(
                        lambda value: f"{value:,g}원"
                    )

                    labels = [
                        f"{value:,g}원"
                        for value in sorted(
                            same["기본요금_원"].unique()
                        )
                    ]

                    fig = px.bar(
                        grouped,
                        x="요금_라벨",
                        y="건수",
                        color="요금유형",
                        text="건수",
                        barmode="stack",
                        color_discrete_map=FEE_COLORS,
                        category_orders={
                            "요금_라벨": labels,
                            "요금유형": FEE_ORDER
                        },
                        custom_data=["요금유형"],
                        labels={
                            "요금_라벨": "주차기본요금",
                            "건수": "주차장 등록 건수 (건)",
                            "요금유형": "요금 유형"
                        }
                    )

                    style(fig, 380)

                    fig.update_traces(
                        texttemplate="%{text:,.0f}건",
                        textposition="inside",
                        hovertemplate=(
                            "기본요금: %{x}<br>"
                            "요금 유형: %{customdata[0]}<br>"
                            "주차장 등록 건수: %{y:,.0f}건"
                            "<extra></extra>"
                        )
                    )

                    max_count = (
                        grouped
                        .groupby("기본요금_원")["건수"]
                        .sum()
                        .max()
                    )

                    fig.update_yaxes(
                        range=[0, max(2, max_count * 1.2)],
                        dtick=max(1, int(np.ceil(max_count / 8)))
                    )

                    fig.update_layout(
                        legend=dict(
                            title="",
                            orientation="h",
                            y=1.05
                        )
                    )

                    show(fig, "district_base_fee_by_time")

                    st.caption(
                        f"기본시간 {fmt_num(base_time, '분')}인 "
                        f"{len(same):,}건의 기본요금 중앙값은 "
                        f"{fmt_num(same['기본요금_원'].median(), '원')}입니다."
                    )

                st.caption(
                    f"전체 {len(view):,}건 중 시간·요금이 유효한 기록은 "
                    f"{len(valid):,}건이며, "
                    f"{len(view) - len(valid):,}건은 비교에서 제외했습니다."
                )

                st.caption(
                    "추가요금·감면·무료 조건을 반영한 실제 결제 금액은 "
                    "아닙니다. 기본요금 0원만으로 무료 주차장이라고 "
                    "판단하지 않습니다."
                )

        st.divider()

        with st.expander(
            "추가 비교: 서울 자치구 평균 대비 특성",
            expanded=False
        ):
            st.caption(
                "1배는 자치구 평균과 같다는 뜻입니다. "
                "중앙값·무료 비율은 각각 자치구별 값의 평균을 "
                "기준으로 합니다."
            )

            ratios = pd.DataFrame(
                {
                    "지표": [item[0] for item in metric_specs],
                    "배율": [
                        safe_ratio(summary_row[col], city_means[col])
                        for _, col, _, _ in metric_specs
                    ]
                }
            )

            valid_ratios = ratios.dropna(subset=["배율"])

            if valid_ratios.empty:
                st.info("평균 대비 배율을 계산할 유효한 값이 없습니다.")

            else:
                fig = px.bar(
                    valid_ratios,
                    x="지표",
                    y="배율",
                    text="배율"
                )

                style(fig)

                fig.update_traces(
                    marker_color=[
                        TEAL if value >= 1 else BLUE
                        for value in valid_ratios["배율"]
                    ],
                    texttemplate="%{text:.2f}배",
                    textposition="outside",
                    hovertemplate=(
                        "%{x}<br>"
                        "자치구 평균 대비 %{y:.2f}배"
                        "<extra></extra>"
                    )
                )

                fig.add_hline(
                    y=1,
                    line_dash="dash",
                    line_color=ORANGE,
                    annotation_text="자치구 평균 = 1.00"
                )

                fig.update_yaxes(
                    title_text="자치구 평균 대비 배율",
                    range=[
                        0,
                        max(
                            1.35,
                            valid_ratios["배율"].max() * 1.2
                        )
                    ]
                )

                show(fig, "district_vs_seoul")

            unavailable = ratios.loc[
                ratios["배율"].isna(),
                "지표"
            ].tolist()

            if unavailable:
                st.caption(
                    "정보가 없거나 기준 평균이 0이어서 계산하지 않은 지표: "
                    + ", ".join(unavailable)
                )

            st.caption(
                "평균은 CSV에 자치구가 확인되는 수록 기록이 있는 "
                f"{len(district_summary)}개 구를 대상으로 하며, "
                "지표별 결측값은 제외합니다."
            )

    note(
        "위치와 개별 후보를 확인하려면 ‘공영주차장 탐색’에서 "
        "목적지 주변 또는 자치구 전체 검색을 이용해 보세요."
    )

# =========================================================
# 7. 조건별 공영주차장 탐색
# =========================================================
with tab1:
    st.markdown(f"### {search_district} 공영주차장 탐색")
    st.caption(
        "위에서 선택한 자치구·요금 유형·최소 주차면수에 맞는 "
        "공영주차장을 표시합니다. "
        "검색 결과 목록과 CSV 다운로드는 이 화면 하단에서 확인하세요."
    )
    valid_coords = filtered_view["위도"].between(-90, 90) & filtered_view["경도"].between(-180, 180) & filtered_view["위도"].ne(0) & filtered_view["경도"].ne(0)
    map_data = filtered_view.loc[valid_coords].copy()
    st.markdown(f"**조건에 맞는 주차장 등록 건수 {len(filtered_view):,}건 · 지도 표시 {len(map_data):,}건**")
    excluded = len(filtered_view) - len(map_data)
    if excluded:
        st.caption(f"좌표 정보가 없거나 유효하지 않은 {excluded:,}건은 지도에서 제외했습니다.")
    if not selected_fee_types:
        st.info("요금 유형을 하나 이상 선택해 주세요.")
    elif search_view.empty:
        st.info("선택한 구의 공영주차장 수록 기록이 없습니다. 실제 시설이 없다는 뜻은 아닙니다.")
    elif filtered_view.empty:
        st.info("조건에 맞는 기록이 없습니다. 최소 주차면수를 낮추거나 요금 유형을 추가해 주세요.")
    elif map_data.empty:
        st.info(
            "조건에 맞는 기록은 있지만 지도에 표시할 "
            "유효한 좌표가 없습니다. 이 화면 하단의 목록을 확인하세요."
        )
    else:
        fig = px.scatter_map(map_data, lat="위도", lon="경도", color="요금유형", hover_name="주차장명",
            hover_data={"규모_면": True, "주소": True, "원자료행": True, "위도": False, "경도": False},
            labels={"규모_면": "주차면수 (면)", "요금유형": "요금 유형", "원자료행": "원자료 행"},
            category_orders={"요금유형": FEE_ORDER}, color_discrete_map=FEE_COLORS,
            map_style="carto-positron", zoom=12, center={"lat": map_data["위도"].mean(), "lon": map_data["경도"].mean()})
        fig.update_traces(marker=dict(size=13, opacity=.85))
        style(fig, 570)
        fig.update_layout(dragmode="pan", margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=1.05, title=""))
        show(fig, "parking_map", is_map=True)
        st.caption("점 위에 마우스를 올리면 주차장명·주차면수·주소를 확인할 수 있습니다. 같은 좌표의 기록은 점이 겹칠 수 있습니다.")
    if not filtered_view.empty:
        st.markdown("#### 현재 조건에 맞는 주차장 중 규모 상위 10건")
        st.caption("주차면수가 큰 순서로 수록 기록을 비교합니다. 규모는 실시간 빈자리나 이용 편의성을 뜻하지 않습니다.")
        top = filtered_view.nlargest(10, "규모_면").sort_values("규모_면")
        fig = px.bar(top, x="규모_면", y="행ID", orientation="h", color="요금유형", color_discrete_map=FEE_COLORS,
            custom_data=["주소", "원자료행", "주차장명"], labels={"규모_면": "주차면수 (면)", "행ID": "", "요금유형": "요금 유형"})
        style(fig, 470)
        fig.update_traces(texttemplate="%{x:,.0f}면", textposition="outside", cliponaxis=False,
            hovertemplate="%{customdata[2]}<br>%{x:,.0f}면<br>%{customdata[0]}<br>원자료 %{customdata[1]}행<extra></extra>")
        fig.update_xaxes(range=[0, max(1, top["규모_면"].max() * 1.28)], showgrid=True, gridcolor="#E8EDF2")
        fig.update_yaxes(type="category", categoryorder="array", categoryarray=top["행ID"].tolist(), tickmode="array", tickvals=top["행ID"].tolist(), ticktext=top["주차장명"].tolist(), title_text="")
        show(fig, "top10_parking")
        largest = filtered_view["규모_면"].max()
        largest_rows = filtered_view.loc[filtered_view["규모_면"].eq(largest)]
        names = "·".join(largest_rows["주차장명"].head(3).tolist())
        if len(largest_rows) > 3:
            names += f" 외 {len(largest_rows) - 3}건"
        insight(f"현재 조건에서 최대 규모는 {fmt_num(largest, '면')}이며, 해당 기록은 {names}입니다.")
    st.divider()
    st.markdown(
        f"### {search_district} 자치구 전체 검색 결과"
    )

    st.caption(
        "이 화면 위에서 선택한 자치구·요금 유형·최소 주차면수 "
        "조건을 적용한 목록입니다. "
        "현재 검색 결과를 CSV로 내려받을 수 있습니다."
    )
    if not selected_fee_types:
        st.info("요금 유형을 하나 이상 선택해 주세요.")
    elif filtered_view.empty:
        st.info("조건에 맞는 기록이 없습니다. 최소 주차면수를 낮추거나 요금 유형을 추가해 주세요. 규모 정보가 없는 기록은 최소값 0에서도 제외됩니다.")
    shown = filtered_view[["주차장명", "자치구", "규모_면", "요금유형", "주소", "원자료행"]].rename(columns={"규모_면": "주차면수 (면)", "요금유형": "요금 유형", "원자료행": "원자료 행"})
    st.dataframe(shown, hide_index=True, width="stretch")
    st.download_button("현재 필터 결과 CSV 다운로드", filtered_view.to_csv(index=False).encode("utf-8-sig"), file_name=f"seoul_parking_{search_district}.csv", mime="text/csv", disabled=filtered_view.empty)
    st.caption("목록은 정제한 주차면수·요금 유형을 표시합니다. 다운로드에는 원자료 열과 정제·분석용 열을 함께 포함합니다.")

# =========================================================
# 8. 분석 질문 · 주요 발견 · 분석 결론
# =========================================================

with tab4:
    st.markdown("### 분석 질문")

    st.info(
        "서울에서 자차로 이동하기 전, 지역의 주차 현황과 "
        "공영주차장의 위치·규모·요금 정보를 함께 살펴 "
        "목적지에 맞는 주차 후보를 어떻게 좁힐 수 있을까?"
    )

    st.write(
        "자차로 낯선 지역을 방문할 때는 ‘어디에 주차할 수 있을지’, "
        "‘목적지에서 얼마나 떨어져 있는지’, "
        "‘어떤 요금 조건을 확인해야 하는지’가 고민이 됩니다. "
        "이 대시보드는 이러한 고민에서 출발하여, "
        "방문 전에 지역의 주차 현황을 이해하고 "
        "공영주차장 후보를 비교할 수 있도록 구성했습니다."
    )

    st.markdown(
        "1. **지역 비교:** 자동차 수와 면적을 고려하면 "
        "자치구별 주차면수의 상대적 위치는 어떻게 달라지는가?\n"
        "2. **시설 비교:** 관심 지역의 공영주차장은 어떤 규모와 "
        "유형으로 구성되며, 같은 기본시간의 요금은 얼마나 다른가?\n"
        "3. **방문 후보 탐색:** 목적지 주변에서 거리·규모·요금 유형을 "
        "함께 고려하여 어떤 후보를 추릴 수 있는가?"
    )

    # -------------------------------------------------
    # 해석에 사용할 자료
    # 기존 차트용 변수를 덮어쓰지 않도록 finding_ 접두사 사용
    # -------------------------------------------------

    finding_df = parking_area[
        [
            "자치구",
            "자동차등록대수",
            "통계주차면수",
            "확보율",
            "면적_km2",
            "면적당주차면수"
        ]
    ].copy()

    finding_df["총량순위"] = (
        finding_df["통계주차면수"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    finding_df["밀도순위"] = (
        finding_df["면적당주차면수"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    finding_changed_count = int(
        finding_df["총량순위"].ne(finding_df["밀도순위"]).sum()
    )

    finding_rate_median = finding_df["확보율"].median()
    finding_density_median = finding_df["면적당주차면수"].median()

    finding_candidates = finding_df.loc[
        finding_df["확보율"].lt(finding_rate_median)
        & finding_df["면적당주차면수"].lt(finding_density_median)
    ].sort_values("자치구")

    finding_selected = finding_df.loc[
        finding_df["자치구"].eq(selected_district)
    ]

    finding_public = seoul.loc[
        seoul["자치구"].eq(selected_district)
    ].copy()

    finding_sizes = finding_public["규모_면"]
    finding_sizes = finding_sizes.loc[
        np.isfinite(finding_sizes) & finding_sizes.ge(0)
    ]

    st.divider()
    st.markdown("### 그래프에서 확인한 주요 발견")

    st.caption(
        f"지역 비교는 서울 {len(finding_df)}개 자치구 기준입니다. "
        f"시설 사례는 선택한 {selected_district}의 전체 공영주차장 "
        "수록 기록 기준이며, 검색 화면의 필터는 적용하지 않습니다."
    )

    # -------------------------------------------------
    # 1. 자동차 수와 주차면수
    # -------------------------------------------------

    st.markdown("#### 1. 자동차 규모가 비슷한 지역의 주차면수 비교")

    finding_x = finding_df["자동차등록대수"].to_numpy(dtype=float)
    finding_y = finding_df["통계주차면수"].to_numpy(dtype=float)

    if len(finding_x) >= 2 and np.ptp(finding_x) > 0:
        finding_slope, finding_intercept = np.polyfit(
            finding_x, finding_y, 1
        )

        finding_predicted = (
            finding_slope * finding_x + finding_intercept
        )

        finding_sst = np.sum(
            (finding_y - finding_y.mean()) ** 2
        )

        if finding_sst > 0:
            finding_r2 = (
                1
                - np.sum((finding_y - finding_predicted) ** 2)
                / finding_sst
            )

            st.write(
                f"자동차등록대수와 주차면수의 회귀모형은 "
                f"R²가 {finding_r2:.3f}로, 이 자료에서 자치구별 "
                f"주차면수 변동의 약 {finding_r2 * 100:.1f}%를 "
                "설명합니다."
            )

    if not finding_selected.empty:
        finding_row = finding_selected.iloc[0]

        finding_others = finding_df.loc[
            finding_df["자치구"].ne(selected_district)
        ].copy()

        finding_others["자동차수차이"] = (
            finding_others["자동차등록대수"]
            - finding_row["자동차등록대수"]
        ).abs()

        if not finding_others.empty:
            finding_nearest = (
                finding_others
                .sort_values(["자동차수차이", "자치구"])
                .iloc[0]
            )

            finding_gap = (
                finding_row["통계주차면수"]
                - finding_nearest["통계주차면수"]
            )

            if finding_gap > 0:
                finding_gap_text = (
                    f"{selected_district}가 "
                    f"{finding_gap:,.0f}면 더 많습니다."
                )
            elif finding_gap < 0:
                finding_gap_text = (
                    f"{selected_district}가 "
                    f"{abs(finding_gap):,.0f}면 더 적습니다."
                )
            else:
                finding_gap_text = "두 구가 같습니다."

            insight(
                f"{selected_district}와 "
                f"{finding_nearest['자치구']}의 자동차등록대수는 "
                f"각각 {finding_row['자동차등록대수']:,.0f}대와 "
                f"{finding_nearest['자동차등록대수']:,.0f}대입니다. "
                f"차이는 {finding_nearest['자동차수차이']:,.0f}대이며, "
                f"주차면수는 {finding_gap_text} "
                "등록 자동차 100대당 주차면수는 각각 "
                f"{finding_row['확보율']:.1f}면과 "
                f"{finding_nearest['확보율']:.1f}면입니다."
            )

    st.write(
        "**해석:** 전체적인 관계와 개별 지역 사이의 차이는 "
        "구분해서 살펴야 합니다. 주차면수의 차이를 이해하려면 "
        "등록 자동차 규모와 대비한 값을 함께 확인해야 합니다."
    )

    st.caption(
        "회귀분석과 두 구 비교는 인과관계나 적정 주차면수를 "
        "판정하지 않습니다. 면적·방문 차량 등 다른 조건을 "
        "통제한 비교는 아닙니다."
    )

    # -------------------------------------------------
    # 2. 총량과 밀도
    # -------------------------------------------------

    st.markdown("#### 2. 지역 크기를 고려하면 달라지는 주차면수 순위")

    st.write(
        f"서울 {len(finding_df)}개 구 중 {finding_changed_count}개 구는 "
        "전체 주차면수 순위와 면적당 주차면수 순위가 다릅니다."
    )

    if not finding_selected.empty:
        finding_row = finding_selected.iloc[0]

        insight(
            f"{selected_district}는 전체 주차면수가 "
            f"{finding_row['통계주차면수']:,.0f}면으로 "
            f"{int(finding_row['총량순위'])}위입니다. "
            f"면적 {finding_row['면적_km2']:.2f}㎢로 나누면 "
            f"1㎢당 {finding_row['면적당주차면수']:,.1f}면으로 "
            f"{int(finding_row['밀도순위'])}위입니다."
        )

    st.write(
        "**해석:** 총량은 지역 전체의 규모를, 밀도는 지역 크기를 "
        "고려한 상대적 특성을 보여줍니다. 두 그래프를 함께 보면 "
        "총량 순위만으로 드러나지 않는 지역 간 차이를 확인할 수 있습니다."
    )

    st.caption(
        "순위 차이는 시간에 따른 변화가 아닙니다. "
        "밀도가 높다는 사실이 목적지 주변의 접근성까지 "
        "좋다는 뜻은 아닙니다."
    )

    # -------------------------------------------------
    # 3. 확보율·밀도·추가 점검 후보
    # -------------------------------------------------

    st.markdown("#### 3. 확보율과 밀도에서 다르게 나타나는 지역 특성")

    finding_pair = None
    finding_pair_scope = ""

    for finding_pool, finding_scope in [
        (finding_candidates, "추가 점검 후보"),
        (finding_df, "전체 자치구")
    ]:
        finding_records = (
            finding_pool.sort_values("자치구").to_dict("records")
        )
        finding_pairs = []

        for i, first in enumerate(finding_records):
            for second in finding_records[i + 1:]:
                rate_gap = first["확보율"] - second["확보율"]
                density_gap = (
                    first["면적당주차면수"]
                    - second["면적당주차면수"]
                )

                if rate_gap * density_gap < 0:
                    if rate_gap > 0:
                        higher_rate, lower_rate = first, second
                    else:
                        higher_rate, lower_rate = second, first

                    finding_pairs.append(
                        (abs(density_gap), higher_rate, lower_rate)
                    )

        if finding_pairs:
            finding_pair = max(
                finding_pairs, key=lambda item: item[0]
            )
            finding_pair_scope = finding_scope
            break

    if finding_pair is not None:
        _, finding_high, finding_low = finding_pair

        insight(
            f"{finding_high['자치구']}의 확보율은 "
            f"{finding_high['확보율']:.1f}%로 "
            f"{finding_low['자치구']}의 "
            f"{finding_low['확보율']:.1f}%보다 높지만, "
            "1㎢당 주차면수는 각각 "
            f"{finding_high['면적당주차면수']:,.1f}면과 "
            f"{finding_low['면적당주차면수']:,.1f}면으로 "
            "비교 방향이 반대입니다."
        )

        st.caption(
            f"{finding_pair_scope} 중 두 지표의 비교 방향이 반대인 "
            "조합에서 밀도 차이가 가장 큰 두 구를 예시로 표시했습니다."
        )
    else:
        st.write(
            "현재 자료에서는 확보율과 밀도의 비교 방향이 "
            "반대인 자치구 조합이 확인되지 않습니다."
        )

    st.write(
        f"확보율 중앙값 {finding_rate_median:.1f}%와 "
        f"밀도 중앙값 {finding_density_median:,.1f}면/㎢보다 "
        f"두 값이 모두 낮은 구는 {len(finding_candidates)}개입니다."
    )

    if not finding_candidates.empty:
        st.caption(
            "추가 점검 후보: "
            + ", ".join(finding_candidates["자치구"].tolist())
            + " · 자치구 이름순"
        )

    st.write(
        "**해석:** 자동차 수 대비 규모와 면적 대비 규모를 "
        "함께 살펴보면 지역을 하나의 순위로만 평가하는 것을 "
        "피할 수 있습니다. 지자체는 각 지표에서 낮게 나타나는 "
        "지역을 확인하고 후속 조사 방향을 구체화할 수 있습니다."
    )

    st.caption(
        "버블 크기는 별도 자료인 공영주차장 CSV의 면수 합계입니다. "
        "부족분이나 공영주차장 비중을 나타내지 않으며, "
        "추가 점검 후보 선정에도 사용하지 않습니다."
    )

    # -------------------------------------------------
    # 4. 규모 분포·평균 비교·주차장 유형
    # -------------------------------------------------

    st.markdown("#### 4. 지역 합계와 개별 공영주차장 규모의 차이")

    if finding_public.empty:
        st.info(
            f"{selected_district}의 공영주차장 수록 기록이 없습니다. "
            "실제 시설이 없다는 뜻은 아닙니다."
        )

    elif finding_sizes.empty:
        st.write(
            f"{selected_district}의 공영주차장 수록 기록은 "
            f"{len(finding_public):,}건이지만 "
            "유효한 규모 정보가 없어 분포를 비교할 수 없습니다."
        )

    else:
        insight(
            f"{selected_district}의 공영주차장 수록 기록은 "
            f"{len(finding_public):,}건이며, "
            f"규모가 유효한 {len(finding_sizes):,}건의 합계는 "
            f"{fmt_num(finding_sizes.sum(), '면')}입니다. "
            f"개별 규모는 {fmt_num(finding_sizes.min(), '면')}부터 "
            f"{fmt_num(finding_sizes.max(), '면')}까지이며, "
            f"중앙값은 {fmt_num(finding_sizes.median(), '면')}, "
            f"평균은 {fmt_num(finding_sizes.mean(), '면')}입니다."
        )

        st.write(
            "중간 50%의 규모는 약 "
            f"{fmt_num(finding_sizes.quantile(0.25), '면')}~"
            f"{fmt_num(finding_sizes.quantile(0.75), '면')}입니다. "
            "지역 합계와 함께 박스플롯을 보면 "
            "개별 기록 사이의 규모 차이를 확인할 수 있습니다."
        )

        # 기존 평균 비교 그래프와 동일한 요약 자료 사용
        finding_summary = district_summary.loc[
            district_summary["자치구"].eq(selected_district)
        ]

        if not finding_summary.empty:
            finding_summary_row = finding_summary.iloc[0]
            finding_ratio_text = []

            for finding_label, finding_col in [
                ("등록 건수", "데이터건수"),
                ("총 주차면수", "총주차면"),
                ("규모 중앙값", "중앙주차면")
            ]:
                finding_mean = district_summary[finding_col].mean()
                finding_value = finding_summary_row[finding_col]

                if (
                    pd.notna(finding_mean)
                    and np.isfinite(finding_mean)
                    and finding_mean > 0
                    and pd.notna(finding_value)
                    and np.isfinite(finding_value)
                ):
                    finding_ratio_text.append(
                        f"{finding_label} "
                        f"{finding_value / finding_mean:.2f}배"
                    )

            if finding_ratio_text:
                st.write(
                    "자치구별 지표 평균과 비교하면 "
                    + " · ".join(finding_ratio_text)
                    + "입니다."
                )

                st.caption(
                    "규모 중앙값은 자치구별 중앙값의 평균과 비교합니다. "
                    "지표별 결측값은 평균 계산에서 제외합니다."
                )

        if "주차장유형" in finding_public.columns:
            finding_types = finding_public.copy()

            finding_types["유형"] = (
                finding_types["주차장유형"]
                .fillna("")
                .astype(str)
                .str.strip()
                .replace("", "미상")
            )

            finding_types["유효면수"] = finding_types["규모_면"].where(
                np.isfinite(finding_types["규모_면"])
                & finding_types["규모_면"].ge(0)
            )

            finding_type_totals = (
                finding_types.groupby("유형")["유효면수"]
                .sum(min_count=1)
                .dropna()
                .sort_values(ascending=False)
            )

            if not finding_type_totals.empty:
                st.write(
                    "유형별로 수록된 주차면수는 "
                    + " · ".join(
                        f"{name} {fmt_num(value, '면')}"
                        for name, value in finding_type_totals.items()
                    )
                    + "입니다."
                )

        st.write(
            "**해석:** 수록된 총면수가 많거나 적다는 사실과 "
            "개별 기록의 대표 규모가 크거나 작다는 사실은 "
            "구분해야 합니다. 분포·평균 대비 배율·유형별 합계를 "
            "함께 보면 수록 자료의 규모와 구성을 더 구체적으로 "
            "이해할 수 있습니다."
        )

    st.caption(
        "이 결과는 CSV 수록 기록의 특성이며, "
        "지역의 모든 공영주차장 특성을 확정한 것은 아닙니다."
    )

    # -------------------------------------------------
    # 5. 요금 유형·같은 기본시간의 기본요금
    # -------------------------------------------------

    st.markdown("#### 5. 요금 유형과 기본시간을 구분한 비용 비교")

    if not finding_public.empty:
        finding_fee_counts = (
            finding_public["요금유형"]
            .value_counts()
            .reindex(FEE_ORDER, fill_value=0)
        )

        insight(
            f"{selected_district}의 요금 유형은 "
            + " · ".join(
                f"{name} {int(count):,}건"
                f"({count / len(finding_public) * 100:.1f}%)"
                for name, count in finding_fee_counts.items()
                if count > 0
            )
            + "입니다."
        )

        if finding_fee_counts["무료"] == 0:
            st.caption(
                "‘무료’로 분류된 기록은 없습니다. "
                "다만 혼합 유형의 무료 조건까지 없다는 뜻은 아닙니다."
            )

        finding_time_col = detect_col(
            finding_public,
            ["주차기본시간", "기본주차시간", "기본시간"]
        )

        finding_fee_col = detect_col(
            finding_public,
            ["주차기본요금", "기본주차요금", "기본요금"]
        )

        if finding_time_col is not None and finding_fee_col is not None:
            finding_fees = finding_public.copy()

            finding_fees["기본시간_분"] = clean_number(
                finding_fees[finding_time_col]
            )
            finding_fees["기본요금_원"] = clean_number(
                finding_fees[finding_fee_col]
            )

            finding_fees = finding_fees.loc[
                np.isfinite(finding_fees["기본시간_분"])
                & finding_fees["기본시간_분"].gt(0)
                & np.isfinite(finding_fees["기본요금_원"])
                & finding_fees["기본요금_원"].ge(0)
            ]

            if not finding_fees.empty:
                finding_times = sorted(
                    finding_fees["기본시간_분"].unique().tolist()
                )

                finding_time = st.session_state.get(
                    "base_fee_time_selection"
                )

                if finding_time not in finding_times:
                    finding_time = finding_times[0]

                finding_same_time = finding_fees.loc[
                    finding_fees["기본시간_분"].eq(finding_time),
                    "기본요금_원"
                ]

                finding_min_fee = finding_same_time.min()
                finding_max_fee = finding_same_time.max()

                if finding_min_fee < finding_max_fee:
                    finding_fee_range_text = (
                        f"{fmt_num(finding_min_fee, '원')}부터 "
                        f"{fmt_num(finding_max_fee, '원')}까지 다릅니다."
                    )
                else:
                    finding_fee_range_text = (
                        f"{fmt_num(finding_min_fee, '원')}으로 같습니다."
                    )

                st.write(
                    f"기본시간이 {fmt_num(finding_time, '분')}인 "
                    f"{len(finding_same_time):,}건의 기본요금은 "
                    + finding_fee_range_text
                    + " 중앙값은 "
                    + fmt_num(finding_same_time.median(), "원")
                    + "입니다."
                )

                st.caption(
                    "‘공영주차장 특성’에서 선택한 기본시간을 사용합니다. "
                    "선택값이 없으면 가장 짧은 유효 기본시간을 사용합니다."
                )
            else:
                st.write(
                    "기본시간과 기본요금이 함께 유효한 기록이 없어 "
                    "동일 기본시간의 요금 비교는 할 수 없습니다."
                )
        else:
            st.write(
                "기본시간 또는 기본요금 열이 없어 "
                "동일 기본시간의 요금 비교는 할 수 없습니다."
            )

        st.write(
            "**해석:** 요금 유형은 유료·무료·혼합의 구성을 "
            "파악하는 정보이고, 기본요금은 일정 기본시간에 대해 "
            "등록된 금액입니다. 먼저 기본시간을 맞춘 뒤 금액을 "
            "비교해야 서로 다른 시간 단위의 요금을 "
            "직접 비교하는 오류를 피할 수 있습니다."
        )

        st.caption(
            "같은 기본시간이라도 추가요금·감면 조건은 다를 수 있습니다. "
            "기본요금 0원만으로 무료 주차장이라고 판단하지 않습니다."
        )
    else:
        st.info("요금 구성을 비교할 수록 기록이 없습니다.")

    # -------------------------------------------------
    # 발견을 검색에 활용
    # -------------------------------------------------

    st.divider()
    st.markdown("### 발견을 실제 방문 후보 탐색에 활용하기")

    st.write(
        "지역 통계와 시설 특성을 확인한 다음에는 목적지 주변 검색으로 "
        "비교 범위를 좁힐 수 있습니다. 목적지와 검색 반경을 정하고 "
        "요금 유형·최소 주차면수를 조절하면, 자치구 경계와 관계없이 "
        "조건에 맞는 수록 기록을 탐색합니다."
    )

    st.markdown(
        "- **목적지 주변 지도·거리와 규모 비교:** "
        "선택한 목적지에서 후보가 얼마나 떨어져 있는지와 "
        "규모가 얼마나 다른지 함께 확인합니다.\n"
        "- **자치구 전체 지도·규모 상위 10건:** "
        "선택한 구의 검색 조건에 맞는 기록 중 "
        "규모가 큰 후보와 위치를 확인합니다.\n"
        "- **검색 결과 목록·CSV:** "
        "후보의 이름·주소·규모·요금 유형을 확인하고 "
        "비교할 목록을 저장합니다."
    )

    st.write(
        "**활용:** 지역 전체에서 규모가 큰 시설과 내 목적지에 "
        "적합한 후보는 구분해서 확인해야 합니다. 목적지가 정해졌다면 "
        "거리 조건으로 먼저 범위를 좁히고, 그 안에서 규모와 "
        "요금 정보를 비교하는 방식으로 이용할 수 있습니다."
    )

    st.caption(
        "이 부분은 고정된 통계적 발견이 아니라 분석 결과의 활용 과정입니다. "
        "검색 결과는 목적지와 조건에 따라 달라지며, "
        "표시 거리는 실제 이동 경로가 아닌 직선거리입니다."
    )

    # -------------------------------------------------
    # 분석 결론
    # -------------------------------------------------

    st.divider()
    st.markdown("### 분석 결론")

    st.markdown(
        "#### 1. 지역 전체의 규모와 방문할 시설의 조건은 "
        "구분해서 판단해야 합니다"
    )

    st.write(
        f"서울 {len(finding_df)}개 구 중 {finding_changed_count}개 구는 "
        "총량과 밀도 순위가 달랐습니다. "
        "공영주차장 분석에서도 지역 합계와 개별 기록의 "
        "대표 규모·분포를 따로 확인할 수 있습니다. "
        "이는 지역 비교에 사용하는 지표와 "
        "실제 방문 후보를 고르는 정보의 역할이 다름을 보여줍니다."
    )

    st.write(
        "**지역을 비교할 때는 자동차 수·면적 대비 지표를, "
        "방문을 준비할 때는 개별 시설의 위치·규모·요금 조건을 "
        "함께 사용해야 합니다.** "
        "지역 순위를 개별 시설의 이용 편의성 순위로 "
        "그대로 옮겨 해석해서는 안 됩니다."
    )

    st.markdown(
        "#### 2. 운전자에게 필요한 것은 자신의 조건으로 "
        "후보를 비교할 정보입니다"
    )

    st.write(
        "규모 분포는 개별 기록의 주차면수 차이를, "
        "유형별 합계는 수록 면수의 구성을 보여줍니다. "
        "요금 유형과 동일 기본시간의 요금 비교는 "
        "방문 전에 확인할 비용 조건을 구체화합니다. "
        "이 정보들을 목적지 주변 검색과 연결하면 "
        "어디를 방문 후보로 삼고 어떤 조건을 추가로 "
        "확인할지 정리할 수 있습니다."
    )

    st.write(
        "**이 대시보드는 방문 전 주차 후보를 찾고 비교하는 데 "
        "필요한 정보를 제공합니다.** "
        "실시간 빈자리나 주차 성공 여부를 예측하는 기능과는 "
        "구분하여 활용해야 합니다."
    )

    st.markdown(
        "#### 3. 지자체에는 지역 특성에 맞는 후속 조사 방향을 제시합니다"
    )

    if not finding_candidates.empty:
        st.write(
            "확보율과 밀도가 모두 자치구 중앙값보다 낮은 "
            f"{len(finding_candidates)}개 구는 "
            "세부 현황을 살펴볼 후보입니다. "
            "두 지표의 수준을 함께 확인하면 "
            "일괄적으로 주차장을 늘려야 한다는 결론보다, "
            "어느 측면을 추가로 조사할지 질문을 구체화할 수 있습니다."
        )
    else:
        st.write(
            "현재 기준에 해당하는 추가 점검 후보는 없습니다. "
            "다만 자치구 전체의 지표만으로 구 내부의 "
            "주차 불편 여부를 판단할 수는 없습니다."
        )

    st.markdown(
        "- **자동차 수 대비 규모 확인:** "
        "야간 이용률·방문 차량·시설별 이용 제한을 추가 조사합니다.\n"
        "- **지역 내부의 분포 확인:** "
        "산·하천 등 토지 구성을 고려하고, "
        "주거지·목적지 주변의 동별 시설 분포와 접근 거리를 확인합니다."
    )

    st.caption(
        "위 항목은 후속 조사에 필요한 정보이며, "
        "현재 대시보드에서 분석한 자료는 아닙니다."
    )

    st.success(
        "이 대시보드의 가치는 ‘지역 현황 이해 → 시설 특성 비교 → "
        "목적지에 맞는 후보 탐색’을 연결한다는 데 있습니다. "
        "운전자에게는 방문 전 비교할 정보를 제공하고, "
        "지자체에는 지역 간 차이에 근거한 후속 조사 방향을 제시합니다."
    )

    st.divider()

    st.markdown("### 해석의 한계")

    st.markdown(
        "**1. 추가 점검 후보는 주차 부족 지역을 뜻하지 않습니다.**  \n"
        "후보는 확보율과 밀도가 모두 자치구 중앙값보다 낮다는 "
        "상대적 기준으로 선정했습니다. 중앙값은 적정 주차면수나 "
        "법정 기준이 아니므로, 후보 선정 결과를 주차장 신설 "
        "우선순위로 해석할 수 없습니다. 후보에 포함되지 않은 구에도 "
        "특정 동이나 시간대의 주차 불편이 있을 수 있습니다."
    )

    st.markdown(
        "**2. 확보율은 실제 주차 수요와 이용 가능 공간을 "
        "직접 비교한 값이 아닙니다.**  \n"
        "자동차등록대수에는 방문·통근 차량과 시간대별 차량 이동이 "
        "반영되지 않습니다. 전체 주차면수에는 아파트·건물처럼 "
        "이용 대상이 제한된 공간도 포함됩니다. 따라서 확보율이 "
        "100%를 넘더라도 누구나 이용할 주차 공간이 충분하다는 "
        "뜻은 아닙니다."
    )

    st.markdown(
        "**3. 면적당 주차면수는 시설의 접근성이나 고른 분포를 "
        "보여주지 않습니다.**  \n"
        "행정구역 면적에는 산·하천 등이 포함되며, 자치구 안에서도 "
        "주차시설의 위치와 주거·상업지역의 구성이 다릅니다. "
        "밀도가 낮은 원인을 주차시설 부족으로 단정하거나, "
        "밀도가 높은 구에서 목적지 주변 주차가 편리하다고 "
        "판단할 수 없습니다."
    )

    st.markdown(
        "**4. 지표 간 관계와 회귀선은 원인이나 적정 공급량을 "
        "설명하지 않습니다.**  \n"
        "확보율과 밀도는 전체 주차면수를 공통 분자로 사용하므로 "
        "서로 독립된 두 증거가 아닙니다. 자동차 수와 주차면수의 "
        "회귀분석도 25개 자치구 사이의 관계를 요약한 것입니다. "
        "R²가 높더라도 인과관계나 예측 정확도를 뜻하지 않으며, "
        "회귀선 아래에 있다는 이유로 주차 공간이 부족하다고 "
        "판정할 수 없습니다."
    )

    st.markdown(
        "**5. 공영주차장 분석은 CSV에 수록된 기록에 한정됩니다.**  \n"
        "모든 공영주차장이 빠짐없이 수록되었는지, 동일 시설이 "
        "중복 등록되었는지는 별도의 시설 명부와 대조하지 않았습니다. "
        "따라서 등록 건수는 고유 시설 수와 다를 수 있고, "
        "규모·요금 정보의 결측이나 중복이 합계와 분포에 "
        "영향을 줄 수 있습니다. 수록 건수가 적은 구는 "
        "소수 기록에 따라 비율이 크게 달라질 수 있습니다."
    )

    st.markdown(
        "**6. 지역 통계와 검색 결과는 범위·시점이 다릅니다.**  \n"
        "공식 주차 통계와 면적 자료는 2025년 기준이지만, "
        "공영주차장 CSV는 기록별 기준일을 따릅니다. "
        "따라서 두 자료를 나누거나 빼서 공영주차장 비중·수록률·"
        "주차 부족분을 계산하지 않습니다. 목적지 검색의 거리는 "
        "직선거리이며, 실제 이동 거리와 다릅니다. "
        "등록 기본요금도 추가요금·감면을 반영한 최종 비용이 아니며, "
        "실시간 빈자리와 실제 이용 가능 여부는 제공하지 않습니다."
    )

    st.info(
        "이 결과는 지역 간 차이를 비교하고 추가 조사 대상과 "
        "방문 후보를 탐색하는 데 활용할 수 있습니다. "
        "지자체의 사업 결정에는 동별 시설 분포·시간대별 이용률·"
        "방문 차량·주차 민원 등의 추가 자료가 필요하며, "
        "시민은 방문 전 운영기관의 이용 조건과 요금을 확인해야 합니다."
    )

    st.divider()


    # 이 아래에 기존 데이터 출처·집계 기준·한계·
    # AI 활용·데이터 점검 코드를 그대로 유지하세요.


    # -------------------------------------------------
    # 출처와 핵심 집계 기준
    # -------------------------------------------------

    st.divider()
    st.markdown("### 데이터 출처와 집계 기준")

    st.markdown(
        "**① 서울시 「주차장 확보율」 통계 · 2025년**  \n"
        "`parking_stats_2025.csv` · 분석 단위: 서울 25개 자치구  \n"
        "자동차등록대수·전체 주차면수·확보율을 사용합니다. "
        "주차면수에는 공영·민영·건축물 부설주차장 등이 포함됩니다.  \n"
        "[출처 보기]"
        "(https://data.seoul.go.kr/dataList/OA-11791/S/1/datasetView.do)"
    )

    st.markdown(
        "**② 서울시 「행정구역(구별)」 통계 · 2025년**  \n"
        "`district_area_2025.csv` · 분석 단위: 서울 25개 자치구  \n"
        "자치구 면적을 ①과 이름으로 일대일 연결하여 "
        "면적당 주차면수를 계산합니다.  \n"
        "[출처 보기]"
        "(https://stat.eseoul.go.kr/statHtml/statHtml.do?"
        "orgId=201&tblId=DT_201004_O010001)"
    )

    st.markdown(
        "**③ 공공데이터포털 「전국주차장정보표준데이터」**  \n"
        "`parking.csv` · 분석 단위: 개별 주차장 등록 기록  \n"
        "도로명주소 또는 지번주소가 ‘서울특별시’로 시작하고, "
        "주차장구분이 ‘공영’인 행을 사용합니다. "
        "등록 건수는 고유 시설 수가 아니라 원자료의 행 수입니다.  \n"
        "[출처 보기]"
        "(https://www.data.go.kr/data/15012896/standard.do)"
    )

    st.caption(
        "공식 통계와 개별 주차장 CSV는 집계 범위·기준 시점이 다릅니다. "
        "CSV를 공식 통계의 세부 목록으로 간주하거나, 두 자료로 "
        "공영주차장 비중·수록률·주차 부족분을 계산하지 않습니다."
    )

    with st.expander("상세 계산 기준과 검색 범위"):

        st.markdown(
            "**공식 지표와 후보**  \n"
            "확보율 = 전체 주차면수 ÷ 자동차등록대수 × 100. "
            "면적당 주차면수 = 전체 주차면수 ÷ 자치구 면적. "
            "중앙값은 25개 구 값을 정렬했을 때 13번째 값입니다. "
            "후보는 두 지표가 각각의 중앙값보다 모두 낮은 구이며, "
            "반올림 전 값으로 판정합니다. 동률 순위는 공동 순위입니다."
        )

        st.markdown(
            "**회귀와 비교 대상**  \n"
            "25개 구의 절편 포함 단순선형회귀를 사용합니다. "
            "R²는 이 자료에서 모형이 설명하는 변동의 비율입니다. "
            "비교 대상은 자동차등록대수 차이가 가장 작은 다른 구이며, "
            "차이가 같으면 자치구 이름순으로 선택합니다."
        )

        st.markdown(
            "**공영주차장 집계**  \n"
            "주차구획수를 숫자로 정제하며 음수·무한대·변환 불가 값은 "
            "결측치로 처리합니다. 유효한 값으로 합계·평균·중앙값을 계산하고, "
            "유효한 값이 전혀 없으면 합계는 ‘정보 없음’으로 처리합니다. "
            "무료 비율은 전체 등록 건수 중 ‘무료’ 기록의 비율이며 "
            "혼합은 제외합니다. 유료·무료·혼합 이외 값은 ‘기타·미상’입니다."
        )

        st.markdown(
            "**자치구 평균과 박스플롯**  \n"
            "평균 대비 배율은 자치구가 확인되는 수록 기록이 있는 구의 "
            "지표를 같은 비중으로 평균 내어 비교합니다. "
            "지표별 결측값은 제외하며 기준 평균이 0이거나 없으면 "
            "배율을 계산하지 않습니다. "
            "박스플롯은 선형 보간으로 Q1·Q3를 계산하며, "
            "상자는 Q1~Q3, 실선은 중앙값, 점선은 평균입니다. "
            "수염은 Q1−1.5×IQR부터 Q3+1.5×IQR 안의 실제 최솟값·최댓값입니다. "
            "경계 밖 값도 분석에 포함합니다."
        )

        st.markdown(
            "**버블·유형·기본요금**  \n"
            "버블 면적은 CSV 수록 공영주차면수 합계에 비례합니다. "
            "합계가 없거나 0이면 원을 표시하지 않으며, "
            "버블 크기는 점검 후보 선정에 사용하지 않습니다. "
            "유형별 막대는 유효 주차면수 합계이고 빈 유형은 ‘미상’입니다. "
            "기본요금은 양수인 기본시간과 0원 이상의 유한한 요금 값이 "
            "함께 있는 기록을 사용하여 같은 기본시간끼리 비교합니다. "
            "추가요금·감면을 반영한 실제 비용은 아니며 "
            "기본요금 0원만으로 무료 시설이라고 판단하지 않습니다."
        )

        st.markdown(
            "**선택 조건의 적용 범위**  \n"
            "왼쪽 자치구 선택은 지역 현황·공영주차장 특성·"
            "이 탭의 선택 구 비교 사례와 기준일에 적용됩니다. "
            "서울 전체 후보와 중앙값은 바뀌지 않습니다. "
            "목적지 주변 검색과 자치구 전체 검색은 각각 화면 안의 "
            "별도 조건을 사용합니다. "
            "검색 결과 목록·다운로드도 각 검색 조건을 따릅니다. "
            "규모 결측 기록은 최소 주차면수가 0이어도 검색에서 제외됩니다."
        )

        st.markdown(
            "**거리·지도·원자료 행**  \n"
            "목적지 거리는 좌표로 계산한 지표면상 직선거리이며 "
            "도보·차량 이동거리가 아닙니다. "
            "지도는 위도 −90~90, 경도 −180~180 범위이고 "
            "두 값이 모두 0이 아닌 좌표를 사용합니다. "
            "주소 일치나 실제 서울 내 위치를 검증한 것은 아니며 "
            "동일 좌표는 겹칠 수 있습니다. "
            "원자료 행은 기록을 찾기 위한 번호이지 시설 고유번호가 아닙니다."
        )

        st.markdown(
            "**공영주차장 기준일**  \n"
            "CSV는 기록별 기준일을 따릅니다. 아래 범위는 "
            "선택한 분석 자치구에서 날짜로 해석 가능한 기록의 "
            "가장 이른·늦은 기준일이며 분석 기간이나 다운로드 날짜가 아닙니다."
        )

        if "데이터기준일자" in view.columns:
            conclusion_dates = pd.to_datetime(
                view["데이터기준일자"],
                errors="coerce"
            ).dropna()

            if conclusion_dates.empty:
                st.caption(
                    f"{selected_district}에서 확인 가능한 기준일이 없습니다."
                )
            else:
                st.caption(
                    f"{selected_district} 기준일 범위: "
                    f"{conclusion_dates.min():%Y-%m-%d} ~ "
                    f"{conclusion_dates.max():%Y-%m-%d}"
                )
        else:
            st.caption("원자료에 데이터기준일자 열이 없습니다.")

    st.caption(
        "AI 활용: OpenAI ChatGPT(GPT)와 Google Gemini를 "
        "코드 작성·시각화 설계·수정안 검토·오류 수정·"
        "해석 문장 정리에 활용했습니다. "
        "수치는 공개 자료를 코드로 집계한 결과입니다."
    )

    # -------------------------------------------------
    # 기존 데이터 점검 기능 유지
    # -------------------------------------------------

    with st.expander("데이터 점검 내용 보기"):

        st.write("전국 주차장 등록 건수:", len(data))
        st.write("서울 공영주차장 등록 건수:", len(seoul))
        st.write(
            "공영주차장 기록에서 확인된 자치구 수:",
            int(seoul["자치구"].nunique())
        )
        st.write(
            "자치구 확인 불가 행 수:",
            int(seoul["자치구"].isna().sum())
        )
        st.write(
            "규모 정보가 없는 서울 공영주차장 기록 수:",
            int(seoul["규모_면"].isna().sum())
        )
        st.write(
            "공식 통계·면적 연결 자치구 수:",
            len(parking_area)
        )

        conclusion_unlinked = district_linked.loc[
            district_linked["연결상태"].eq("left_only"),
            "자치구"
        ].tolist()

        st.write(
            "공영주차장 기록이 연결되지 않은 구:",
            ", ".join(conclusion_unlinked)
            if conclusion_unlinked else "없음"
        )

        st.write("서울 공영주차장 데이터 미리보기 — 처음 10행")
        st.dataframe(
            seoul.head(10),
            hide_index=True,
            width="stretch"
        )

        if "주차장관리번호" in seoul.columns:
            conclusion_ids = (
                seoul["주차장관리번호"]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            conclusion_duplicates = seoul.loc[
                conclusion_ids.ne("")
                & conclusion_ids.duplicated(keep=False)
            ]

            st.write(
                "관리번호가 반복되는 행 수:",
                len(conclusion_duplicates)
            )
            st.caption(
                "관리번호 반복이 반드시 동일 시설의 중복을 의미하지는 않습니다."
            )

            conclusion_duplicate_cols = [
                col
                for col in [
                    "주차장관리번호",
                    "주차장명",
                    "자치구",
                    "소재지지번주소",
                    "제공기관명"
                ]
                if col in conclusion_duplicates.columns
            ]

            st.dataframe(
                conclusion_duplicates[conclusion_duplicate_cols]
                .sort_values("주차장관리번호"),
                hide_index=True,
                width="stretch"
            )
