#### AI READINESS WORKING COPY

import json
import html
import numpy as np
import pandas as pd
import folium
import ipywidgets as widgets

from folium.plugins import MarkerCluster
from branca.colormap import LinearColormap
from IPython.display import display, clear_output

from sklearn.neighbors import BallTree
from shapely.geometry import shape


#### 1. SET DATASET REFERENCE YEARS

REFERENCE_YEAR = 2024
DDI_YEAR = 2018
ACS_YEAR = 2024
FCC_YEAR = 2025
IMLS_YEAR = 2024
IPEDS_YEAR = 2024
PIAAC_YEARS = (2012, 2017)

# Keep track of the years represented by the datasets.
# The reference year does not change the original data.

dataset_years = pd.DataFrame({
    "Dataset": [
        "Digital Divide Index",
        "ACS",
        "FCC Broadband",
        "Public Libraries",
        "Colleges and Universities",
        "Adult Literacy"
    ],
    "Year": [
        DDI_YEAR,
        "2020-2024",
        FCC_YEAR,
        IMLS_YEAR,
        "2024-2025",
        "2012-2017"
    ]
})

display(dataset_years)


#### 2. LOAD DATASETS

# County modeling features

features = pd.read_csv(
    r"C:\Users\count\Desktop\CAPSTONE\Cleaned Dataset\model_county_features_scaled.csv",
    dtype={"geoid": str},
    low_memory=False
)

# Public libraries

libraries = pd.read_csv(
    r"C:\Users\count\Desktop\CAPSTONE\pls_fy2024_csv\CSV\pls_fy24_outlet_pud24i.csv",
    encoding="cp1252",
    dtype={"LIBID": str},
    low_memory=False
)

# Colleges and universities

colleges = pd.read_csv(
    r"C:\Users\count\Desktop\CAPSTONE\HD2024\college_details.csv",
    encoding="utf-8-sig",
    dtype={"UNITID": str, "COUNTYCD": str},
    low_memory=False
)

# County geographic boundaries

with open(
    r"C:\Users\count\Desktop\CAPSTONE\AI_Readiness_Dashboard\data\us_county_boundaries.geojson",
    encoding="utf-8"
) as file:
    county_boundaries = json.load(file)


#### 3. DATA CLEANING FUNCTIONS

def standardize_fips(series):
    return (
        pd.to_numeric(series, errors="coerce")
        .astype("Int64")
        .astype("string")
        .str.zfill(5)
    )


def normalize_county(series):
    return (
        series.astype("string")
        .str.upper()
        .str.strip()
        .str.replace(r"\s+COUNTY$", "", regex=True)
        .str.replace(r"[^A-Z0-9]", "", regex=True)
    )


#### 4. PREPARE COUNTY DATA

features["FIPS"] = standardize_fips(features["geoid"])

features = features.set_index("FIPS")

assert features.index.is_unique

florida = features[
    features["state_abbr"] == "FL"
].copy()

assert len(florida) == 67

florida["county_key"] = normalize_county(
    florida["county_name"]
)

county_lookup = dict(
    zip(florida["county_key"], florida.index)
)


#### 5. PREPARE PUBLIC LIBRARY DATA

libraries["FIPS"] = normalize_county(
    libraries["CNTY"]
).map(county_lookup)

libraries["FIPS"] = libraries["FIPS"].where(
    libraries["STABR"] == "FL"
)

# Keep facilities outside the selected area for distance calculations.


#### 6. PREPARE COLLEGE DATA

colleges["FIPS"] = standardize_fips(
    colleges["COUNTYCD"]
)

colleges["FIPS"] = colleges["FIPS"].where(
    colleges["STABBR"] == "FL"
)


#### 7. CLEAN RESOURCE LOCATIONS

def clean_resources(dataframe, prefix):

    dataframe = dataframe.copy()

    dataframe["LATITUDE"] = pd.to_numeric(
        dataframe["LATITUDE"],
        errors="coerce"
    )

    dataframe["LONGITUD"] = pd.to_numeric(
        dataframe["LONGITUD"],
        errors="coerce"
    )

    valid = (
        dataframe["LATITUDE"].between(18, 72)
        & dataframe["LONGITUD"].between(-180, -60)
    )

    print(
        f"{prefix}: {valid.sum():,} mapped, "
        f"{(~valid).sum():,} excluded"
    )

    dataframe = (
        dataframe.loc[valid]
        .reset_index(drop=True)
    )

    dataframe["RESOURCE_ID"] = (
        prefix + "_" + dataframe.index.astype(str)
    )

    return dataframe


libraries = clean_resources(libraries, "LIB")

colleges = clean_resources(colleges, "COL")


#### 8. IDENTIFY RESEARCH UNIVERSITIES

# Use research classifications when they are available.
# Otherwise keep the college data as an accessibility proxy.

if "CARNEGIERSCH" in colleges.columns:

    research_codes = pd.to_numeric(
        colleges["CARNEGIERSCH"],
        errors="coerce"
    )

    colleges = colleges[
        research_codes.isin([1, 2])
    ].copy()

    university_method = "Research classification proxy"

else:

    university_method = "All postsecondary institutions proxy"

    print(
        "Research classifications are not available. "
        "College accessibility will be used as a temporary proxy."
    )


#### 9. SELECT COUNTY BOUNDARIES

florida_boundaries = [
    feature
    for feature in county_boundaries["features"]
    if str(
        feature["properties"]["GEOID"]
    ).zfill(5) in florida.index
]

assert len(florida_boundaries) == 67


#### 10. DISPLAY DATASET SUMMARY

print("Reference year:", REFERENCE_YEAR)
print("DDI year:", DDI_YEAR)

print(f"Counties: {len(florida):,}")

print(
    f"Public libraries: "
    f"{libraries['FIPS'].isin(florida.index).sum():,}"
)

print(
    f"Colleges and universities: "
    f"{colleges['FIPS'].isin(florida.index).sum():,}"
)

print(f"County boundaries: {len(florida_boundaries):,}")

print("University method:", university_method)


#### 11. DEFINE READINESS FEATURES

MODEL_FEATURES = [
    "ddi_infa",
    "ddi_se",
    "log_library_dist",
    "libraries_per_10k",
    "log_r1r2_dist"
]

required_columns = MODEL_FEATURES + [
    "ddi_score",
    "households",
    "literacy_avg",
    "has_ddi"
]

missing_columns = [
    column
    for column in required_columns
    if column not in features.columns
]

if missing_columns:

    raise ValueError(
        f"Missing model columns: {missing_columns}"
    )

for column in required_columns:

    features[column] = pd.to_numeric(
        features[column],
        errors="coerce"
    )

florida = features[
    features["state_abbr"] == "FL"
].copy()


#### 12. CREATE PERCENTILE FUNCTIONS

# Convert each feature to a national percentile.
# Reverse the ranking when lower values are better.

def percentile_rank(series, higher=True):

    series = series.replace(
        [np.inf, -np.inf],
        np.nan
    )

    count = series.count()

    if count <= 1:

        return series.where(series.isna(), 50)

    return (
        (series.rank(ascending=higher) - 1)
        / (count - 1)
        * 100
    )


# Compare modified values against the original distribution.

def reference_rank(values, reference, higher=True):

    direction = 1 if higher else -1

    reference = reference.replace(
        [np.inf, -np.inf],
        np.nan
    )

    reference_values = np.sort(
        reference.dropna().to_numpy() * direction
    )

    if len(reference_values) == 0:

        return pd.Series(
            np.nan,
            index=values.index
        )

    modified_values = values.to_numpy() * direction

    left = np.searchsorted(
        reference_values,
        modified_values,
        side="left"
    )

    right = np.searchsorted(
        reference_values,
        modified_values,
        side="right"
    )

    percentiles = np.clip(
        (left + right - 1)
        / 2
        * 100
        / max(len(reference_values) - 1, 1),
        0,
        100
    )

    return pd.Series(
        percentiles,
        index=values.index
    ).where(values.notna())


#### 13. CALCULATE BASELINE AI READINESS

baseline_readiness = pd.DataFrame(
    index=features.index
)

# Lower digital divide scores indicate better conditions.

baseline_readiness["Infrastructure"] = percentile_rank(
    features["ddi_infa"],
    higher=False
)

baseline_readiness["Socioeconomic"] = percentile_rank(
    features["ddi_se"],
    higher=False
)

# Shorter distances and more libraries improve accessibility.

baseline_readiness["Library Distance"] = percentile_rank(
    features["log_library_dist"],
    higher=False
)

baseline_readiness["Library Availability"] = percentile_rank(
    features["libraries_per_10k"],
    higher=True
)

baseline_readiness["Library Raw"] = baseline_readiness[
    [
        "Library Distance",
        "Library Availability"
    ]
].mean(
    axis=1,
    skipna=False
)

baseline_readiness["Library"] = percentile_rank(
    baseline_readiness["Library Raw"]
)

baseline_readiness["University"] = percentile_rank(
    features["log_r1r2_dist"],
    higher=False
)

# Give each of the four components the same weight.

baseline_readiness["Composite"] = (
    baseline_readiness["Infrastructure"] * 0.25
    + baseline_readiness["Socioeconomic"] * 0.25
    + baseline_readiness["Library"] * 0.25
    + baseline_readiness["University"] * 0.25
)

baseline_readiness["Composite"] = (
    baseline_readiness["Composite"]
    .where(features["has_ddi"] == 1)
)

baseline_readiness["Readiness"] = percentile_rank(
    baseline_readiness["Composite"]
)

display(
    baseline_readiness.loc[florida.index]
    .head()
    .round(3)
)


#### 14. CREATE COUNTY REFERENCE POINTS

# Use one representative point per county for now.
# Population-weighted locations can be added later.

county_points = {}

for feature in florida_boundaries:

    fips = str(
        feature["properties"]["GEOID"]
    ).zfill(5)

    geometry = shape(feature["geometry"])

    point = geometry.representative_point()

    county_points[fips] = [
        point.y,
        point.x
    ]

county_points = pd.DataFrame(
    county_points,
    index=["LATITUDE", "LONGITUD"]
).T

county_points = county_points.reindex(
    florida.index
)


#### 15. CALCULATE DISTANCE TO RESOURCES

def calculate_distances(county_points, resources):

    if resources.empty:

        return pd.Series(
            np.inf,
            index=county_points.index
        )

    resource_coordinates = np.radians(
        resources[
            ["LATITUDE", "LONGITUD"]
        ].to_numpy()
    )

    county_coordinates = np.radians(
        county_points[
            ["LATITUDE", "LONGITUD"]
        ].to_numpy()
    )

    tree = BallTree(
        resource_coordinates,
        metric="haversine"
    )

    distances, indices = tree.query(
        county_coordinates,
        k=1
    )

    # Convert the distances from radians to kilometers.

    return pd.Series(
        distances[:, 0] * 6371,
        index=county_points.index
    )


#### 16. CALCULATE RESOURCE AVAILABILITY

def calculate_library_density(active_libraries):

    library_counts = (
        active_libraries.groupby("FIPS")
        .size()
        .reindex(florida.index, fill_value=0)
    )

    # Use households as a temporary measure of availability.

    households = florida["households"].where(
        florida["households"] > 0
    )

    library_density = (
        library_counts / households * 10000
    )

    return library_density


baseline_library_distance = calculate_distances(
    county_points,
    libraries
)

baseline_university_distance = calculate_distances(
    county_points,
    colleges
)

baseline_library_density = calculate_library_density(
    libraries
)


#### 17. STORE REMOVED RESOURCES

removed_libraries = set()

removed_colleges = set()


#### 18. CREATE COUNTY SELECTION

county_options = [
    (
        florida.loc[fips, "county_name"],
        fips
    )
    for fips in florida.sort_values("county_name").index
]

county_selector = widgets.SelectMultiple(
    options=county_options,
    value=(),
    description="Counties:",
    rows=10,
    layout=widgets.Layout(width="95%")
)


#### 19. CREATE RESOURCE SELECTION CONTROLS

resource_search = widgets.Text(
    value="",
    description="Search:",
    placeholder="Find a library or college",
    layout=widgets.Layout(width="95%")
)

library_selector = widgets.SelectMultiple(
    description="Libraries:",
    rows=12,
    layout=widgets.Layout(width="95%")
)

college_selector = widgets.SelectMultiple(
    description="Colleges:",
    rows=12,
    layout=widgets.Layout(width="95%")
)

apply_button = widgets.Button(
    description="Apply Removals",
    button_style="danger",
    icon="trash",
    layout=widgets.Layout(width="200px")
)

reset_button = widgets.Button(
    description="Reset All Resources",
    button_style="success",
    icon="refresh",
    layout=widgets.Layout(width="200px")
)


#### 20. CREATE MAP CONTROLS

map_selector = widgets.Dropdown(
    options=[
        "Simulated Readiness",
        "Baseline Readiness",
        "Readiness Change",
        "Published DDI",
        "Average Literacy (Scaled)"
    ],
    value="Simulated Readiness",
    description="Map Layer:",
    layout=widgets.Layout(width="95%")
)

opacity_slider = widgets.FloatSlider(
    value=0.7,
    min=0.0,
    max=1.0,
    step=0.1,
    description="Opacity:",
    continuous_update=False
)

show_libraries = widgets.Checkbox(
    value=True,
    description="Show Public Libraries"
)

show_colleges = widgets.Checkbox(
    value=True,
    description="Show Colleges and Universities"
)

show_removed = widgets.Checkbox(
    value=False,
    description="Show Removed Resources"
)

output = widgets.Output()


#### 21. GET SELECTED COUNTIES

def get_selected_counties():

    if county_selector.value:

        return list(county_selector.value)

    # An empty selection displays all counties in the study area.

    return list(florida.index)


#### 22. UPDATE RESOURCE SELECTION OPTIONS

def refresh_resource_options(*args):

    selected_counties = get_selected_counties()

    search = resource_search.value

    resource_groups = [
        (
            library_selector,
            libraries,
            "LIBNAME",
            removed_libraries
        ),
        (
            college_selector,
            colleges,
            "INSTNM",
            removed_colleges
        )
    ]

    for selector, dataframe, name_column, removed in resource_groups:

        subset = dataframe[
            dataframe["FIPS"].isin(selected_counties)
        ].copy()

        if search:

            subset = subset[
                subset[name_column]
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    regex=False,
                    na=False
                )
            ]

        subset = subset.sort_values(name_column)

        selector.options = [
            (
                f"{row[name_column]} - "
                f"{row['CITY']} - "
                f"{florida.loc[row['FIPS'], 'county_name']}",
                row["RESOURCE_ID"]
            )
            for _, row in subset.iterrows()
        ]

        available_ids = set(
            subset["RESOURCE_ID"]
        )

        selector.value = tuple(
            resource_id
            for resource_id in removed
            if resource_id in available_ids
        )


#### 23. CALCULATE MODIFIED AI READINESS

def calculate_scenario():

    active_libraries = libraries[
        ~libraries["RESOURCE_ID"].isin(removed_libraries)
    ].copy()

    active_colleges = colleges[
        ~colleges["RESOURCE_ID"].isin(removed_colleges)
    ].copy()

    # Recalculate access after removing the selected facilities.

    modified_library_distance = calculate_distances(
        county_points,
        active_libraries
    )

    modified_university_distance = calculate_distances(
        county_points,
        active_colleges
    )

    modified_library_density = calculate_library_density(
        active_libraries
    )

    # Compare the original and modified accessibility measures.

    baseline_library_distance_log = np.log1p(
        baseline_library_distance
    )

    modified_library_distance_log = np.log1p(
        modified_library_distance
    )

    baseline_university_distance_log = np.log1p(
        baseline_university_distance
    )

    modified_university_distance_log = np.log1p(
        modified_university_distance
    )

    library_distance_change = (
        reference_rank(
            modified_library_distance_log,
            baseline_library_distance_log,
            higher=False
        )
        - reference_rank(
            baseline_library_distance_log,
            baseline_library_distance_log,
            higher=False
        )
    )

    library_density_change = (
        reference_rank(
            modified_library_density,
            baseline_library_density,
            higher=True
        )
        - reference_rank(
            baseline_library_density,
            baseline_library_density,
            higher=True
        )
    )

    university_distance_change = (
        reference_rank(
            modified_university_distance_log,
            baseline_university_distance_log,
            higher=False
        )
        - reference_rank(
            baseline_university_distance_log,
            baseline_university_distance_log,
            higher=False
        )
    )

    modified_readiness = baseline_readiness.loc[
        florida.index
    ].copy()

    # Apply the estimated accessibility changes to the original scores.

    modified_readiness["Library Distance"] = (
        modified_readiness["Library Distance"]
        + library_distance_change
    ).clip(0, 100)

    modified_readiness["Library Availability"] = (
        modified_readiness["Library Availability"]
        + library_density_change
    ).clip(0, 100)

    modified_readiness["Library Raw"] = (
        modified_readiness[
            [
                "Library Distance",
                "Library Availability"
            ]
        ].mean(
            axis=1,
            skipna=False
        )
    )

    modified_readiness["Library"] = reference_rank(
        modified_readiness["Library Raw"],
        baseline_readiness["Library Raw"]
    )

    modified_readiness["University"] = (
        modified_readiness["University"]
        + university_distance_change
    ).clip(0, 100)

    # Leave infrastructure and socioeconomic conditions unchanged.

    modified_readiness["Composite"] = (
        modified_readiness["Infrastructure"] * 0.25
        + modified_readiness["Socioeconomic"] * 0.25
        + modified_readiness["Library"] * 0.25
        + modified_readiness["University"] * 0.25
    )

    modified_readiness["Composite"] = (
        modified_readiness["Composite"]
        .where(florida["has_ddi"] == 1)
    )

    # Use the original national distribution for comparison.

    modified_readiness["Readiness"] = reference_rank(
        modified_readiness["Composite"],
        baseline_readiness["Composite"]
    )

    original_readiness = baseline_readiness.loc[
        florida.index,
        "Readiness"
    ]

    simulated_readiness = modified_readiness["Readiness"]

    # Resetting all facilities should return the original scores.

    if not removed_libraries and not removed_colleges:

        simulated_readiness = original_readiness.copy()

    results = pd.DataFrame({
        "County": florida["county_name"],
        "Published DDI": florida["ddi_score"],
        "Baseline Readiness": original_readiness,
        "Simulated Readiness": simulated_readiness,
        "Readiness Change": (
            simulated_readiness - original_readiness
        ),
        "Average Literacy (Scaled)": florida["literacy_avg"],
        "Baseline Library Distance": baseline_library_distance,
        "Modified Library Distance": modified_library_distance,
        "Baseline University Distance": baseline_university_distance,
        "Modified University Distance": modified_university_distance
    })

    for component in ["Infrastructure", "Socioeconomic", "Library", "University"]:
        results["Baseline " + component] = baseline_readiness.loc[florida.index, component]
        results["Simulated " + component] = modified_readiness[component]

    # Compare the original and remaining library counts.

    results["Baseline Libraries"] = (
        libraries.groupby("FIPS")
        .size()
        .reindex(florida.index, fill_value=0)
    )

    results["Active Libraries"] = (
        active_libraries.groupby("FIPS")
        .size()
        .reindex(florida.index, fill_value=0)
    )

    results["Removed Libraries"] = (
        results["Baseline Libraries"]
        - results["Active Libraries"]
    )

    # Compare the original and remaining college counts.

    results["Baseline Colleges"] = (
        colleges.groupby("FIPS")
        .size()
        .reindex(florida.index, fill_value=0)
    )

    results["Active Colleges"] = (
        active_colleges.groupby("FIPS")
        .size()
        .reindex(florida.index, fill_value=0)
    )

    results["Removed Colleges"] = (
        results["Baseline Colleges"]
        - results["Active Colleges"]
    )

    return results, active_libraries, active_colleges


#### 24. CREATE MAP COLOR SCALES

def create_color_scale():

    if map_selector.value == "Readiness Change":

        return LinearColormap(
            colors=["red", "white", "green"],
            vmin=-5,
            vmax=5,
            caption="Readiness Change"
        )

    elif map_selector.value == "Average Literacy (Scaled)":

        return LinearColormap(
            colors=["red", "yellow", "green"],
            vmin=-3,
            vmax=3,
            caption="Standardized Average Adult Literacy"
        )

    elif map_selector.value == "Published DDI":

        return LinearColormap(
            colors=["green", "yellow", "red"],
            vmin=0,
            vmax=100,
            caption=f"Published DDI ({DDI_YEAR})"
        )

    return LinearColormap(
        colors=["red", "yellow", "green"],
        vmin=0,
        vmax=100,
        caption=map_selector.value
    )


#### 25. CREATE INTERACTIVE MAP

def create_map(results, active_libraries, active_colleges):

    selected_counties = get_selected_counties()

    m = folium.Map(
        location=[27.8, -81.7],
        zoom_start=7,
        tiles="OpenStreetMap",
        prefer_canvas=True,
        control_scale=True
    )

    color_scale = create_color_scale()

    selected_features = []

    map_columns = [
        "Published DDI",
        "Baseline Readiness",
        "Simulated Readiness",
        "Readiness Change",
        "Average Literacy (Scaled)",
        "Baseline Libraries",
        "Active Libraries",
        "Removed Libraries",
        "Baseline Colleges",
        "Active Colleges",
        "Removed Colleges",
        "Baseline University Distance",
        "Modified University Distance"
    ]

    for feature in florida_boundaries:

        fips = str(
            feature["properties"]["GEOID"]
        ).zfill(5)

        if fips not in selected_counties:

            continue

        properties = feature["properties"].copy()

        for column in map_columns:

            value = results.loc[fips, column]

            properties[column] = (
                round(float(value), 3)
                if pd.notna(value) and np.isfinite(value)
                else None
            )

        selected_features.append({
            **feature,
            "properties": properties
        })

    selected_boundaries = {
        "type": "FeatureCollection",
        "features": selected_features
    }


    #### COUNTY HEATMAP STYLING

    def county_style(feature):

        value = feature["properties"][map_selector.value]

        return {
            "fillColor": (
                color_scale(value)
                if value is not None
                else "gray"
            ),
            "color": "#555555",
            "weight": 1,
            "fillOpacity": opacity_slider.value
        }


    #### COUNTY HEATMAP

    county_layer = folium.GeoJson(
        selected_boundaries,
        name=map_selector.value,
        style_function=county_style,

        highlight_function=lambda feature: {
            "weight": 3,
            "color": "black",
            "fillOpacity": 0.85
        },

        tooltip=folium.GeoJsonTooltip(
            fields=["NAME"] + map_columns,

            aliases=[
                "County:",
                "Published DDI:",
                "Baseline Readiness:",
                "Simulated Readiness:",
                "Readiness Change:",
                "Average Literacy (Scaled):",
                "Original Libraries:",
                "Active Libraries:",
                "Removed Libraries:",
                "Original Colleges:",
                "Active Colleges:",
                "Removed Colleges:",
                "Original university distance (km):",
                "Modified university distance (km):"
            ],

            sticky=True
        )
    ).add_to(m)

    if selected_features:

        m.fit_bounds(county_layer.get_bounds())

    color_scale.add_to(m)


    #### PUBLIC LIBRARY MARKERS

    if show_libraries.value:

        library_cluster = MarkerCluster(
            name="Public Libraries",
            options={
                "chunkedLoading": True,
                "removeOutsideVisibleBounds": True,
                "maxClusterRadius": 60
            }
        ).add_to(m)

        displayed_libraries = active_libraries[
            active_libraries["FIPS"].isin(selected_counties)
        ]

        for _, row in displayed_libraries.iterrows():

            popup = folium.Popup(
                f"""
                <b>{html.escape(str(row['LIBNAME']))}</b>
                <br>Type: Public Library
                <br>County: {html.escape(str(row['CNTY']))}
                <br>City: {html.escape(str(row['CITY']))}
                <br>Address: {html.escape(str(row['ADDRESS']))}
                """,
                max_width=300
            )

            folium.Marker(
                location=[
                    row["LATITUDE"],
                    row["LONGITUD"]
                ],
                popup=popup,
                tooltip=html.escape(str(row["LIBNAME"])),
                icon=folium.Icon(
                    color="blue",
                    icon="book",
                    prefix="fa"
                )
            ).add_to(library_cluster)


    #### COLLEGE AND UNIVERSITY MARKERS

    if show_colleges.value:

        college_cluster = MarkerCluster(
            name="Colleges and Universities",
            options={
                "chunkedLoading": True,
                "removeOutsideVisibleBounds": True,
                "maxClusterRadius": 60
            }
        ).add_to(m)

        displayed_colleges = active_colleges[
            active_colleges["FIPS"].isin(selected_counties)
        ]

        for _, row in displayed_colleges.iterrows():

            popup = folium.Popup(
                f"""
                <b>{html.escape(str(row['INSTNM']))}</b>
                <br>Type: Postsecondary Institution
                <br>County: {html.escape(str(row['COUNTYNM']))}
                <br>City: {html.escape(str(row['CITY']))}
                <br>Address: {html.escape(str(row['ADDR']))}
                """,
                max_width=300
            )

            folium.Marker(
                location=[
                    row["LATITUDE"],
                    row["LONGITUD"]
                ],
                popup=popup,
                tooltip=html.escape(str(row["INSTNM"])),
                icon=folium.Icon(
                    color="purple",
                    icon="graduation-cap",
                    prefix="fa"
                )
            ).add_to(college_cluster)


    #### REMOVED RESOURCE MARKERS

    removed_cluster = MarkerCluster(
        name="Removed Resources",
        show=show_removed.value
    ).add_to(m)

    removed_library_rows = libraries[
        libraries["RESOURCE_ID"].isin(removed_libraries)
        & libraries["FIPS"].isin(selected_counties)
    ]

    removed_college_rows = colleges[
        colleges["RESOURCE_ID"].isin(removed_colleges)
        & colleges["FIPS"].isin(selected_counties)
    ]

    for _, row in removed_library_rows.iterrows():

        folium.Marker(
            location=[
                row["LATITUDE"],
                row["LONGITUD"]
            ],
            tooltip=(
                "Removed: "
                + html.escape(str(row["LIBNAME"]))
            ),
            icon=folium.Icon(
                color="red",
                icon="times",
                prefix="fa"
            )
        ).add_to(removed_cluster)

    for _, row in removed_college_rows.iterrows():

        folium.Marker(
            location=[
                row["LATITUDE"],
                row["LONGITUD"]
            ],
            tooltip=(
                "Removed: "
                + html.escape(str(row["INSTNM"]))
            ),
            icon=folium.Icon(
                color="red",
                icon="times",
                prefix="fa"
            )
        ).add_to(removed_cluster)


    #### MAP LAYER CONTROLS

    folium.LayerControl(
        collapsed=False
    ).add_to(m)

    return m


#### 26. DISPLAY SCENARIO RESULTS

def render_dashboard(*args):

    results, active_libraries, active_colleges = (
        calculate_scenario()
    )

    selected_counties = get_selected_counties()

    selected_results = results.loc[
        selected_counties
    ].copy()

    statewide_baseline = results[
        "Baseline Readiness"
    ].mean()

    statewide_modified = results[
        "Simulated Readiness"
    ].mean()

    selected_baseline = selected_results[
        "Baseline Readiness"
    ].mean()

    selected_modified = selected_results[
        "Simulated Readiness"
    ].mean()

    with output:

        clear_output(wait=True)

        print("AI READINESS SCENARIO ANALYSIS")

        print(f"Reference year: {REFERENCE_YEAR}")
        print(f"Published DDI year: {DDI_YEAR}")
        print(f"Selected counties: {len(selected_counties)}")

        print("\nSTATEWIDE RESULTS")

        print(
            f"Baseline mean county readiness: "
            f"{statewide_baseline:.3f}"
        )

        print(
            f"Simulated mean county readiness: "
            f"{statewide_modified:.3f}"
        )

        print(
            f"Statewide readiness change: "
            f"{statewide_modified - statewide_baseline:+.3f}"
        )

        print("\nSELECTED COUNTY RESULTS")

        print(
            f"Baseline mean county readiness: "
            f"{selected_baseline:.3f}"
        )

        print(
            f"Simulated mean county readiness: "
            f"{selected_modified:.3f}"
        )

        print(
            f"Selected county readiness change: "
            f"{selected_modified - selected_baseline:+.3f}"
        )

        print("\nEDUCATIONAL RESOURCES")

        print(
            f"Original libraries: "
            f"{selected_results['Baseline Libraries'].sum():,}"
        )

        print(
            f"Active libraries: "
            f"{selected_results['Active Libraries'].sum():,}"
        )

        print(
            f"Removed libraries: "
            f"{selected_results['Removed Libraries'].sum():,}"
        )

        print(
            f"Original colleges: "
            f"{selected_results['Baseline Colleges'].sum():,}"
        )

        print(
            f"Active colleges: "
            f"{selected_results['Active Colleges'].sum():,}"
        )

        print(
            f"Removed colleges: "
            f"{selected_results['Removed Colleges'].sum():,}"
        )

        print(
            "\nReadiness summaries are unweighted "
            "means of county scores."
        )

        print(
            "Facility removal changes estimated AI readiness, "
            "not the published DDI."
        )

        print(
            "Accessibility changes are approximate "
            "and should not be interpreted as causal effects."
        )

        print("University method:", university_method)

        # Display the updated map.

        m = create_map(
            results,
            active_libraries,
            active_colleges
        )

        display(m)

        # Display the county comparison table.

        display(
            selected_results
            .sort_values("Readiness Change")
            .round(3)
        )


#### 27. APPLY INDIVIDUAL RESOURCE REMOVALS

def apply_removals(button):

    visible_library_ids = {
        resource_id
        for _, resource_id in library_selector.options
    }

    visible_college_ids = {
        resource_id
        for _, resource_id in college_selector.options
    }

    # Keep removals from counties outside the current selection.

    removed_libraries.difference_update(
        visible_library_ids
    )

    removed_colleges.difference_update(
        visible_college_ids
    )

    removed_libraries.update(
        library_selector.value
    )

    removed_colleges.update(
        college_selector.value
    )

    render_dashboard()


#### 28. RESET ALL RESOURCES

def reset_resources(button):

    removed_libraries.clear()

    removed_colleges.clear()

    refresh_resource_options()

    render_dashboard()


#### 29. COUNTY SELECTION CALLBACK

def county_changed(change):

    refresh_resource_options()

    render_dashboard()


#### 30. CONNECT INTERACTIVE CONTROLS

county_selector.observe(
    county_changed,
    names="value"
)

resource_search.observe(
    refresh_resource_options,
    names="value"
)

map_selector.observe(
    render_dashboard,
    names="value"
)

opacity_slider.observe(
    render_dashboard,
    names="value"
)

show_libraries.observe(
    render_dashboard,
    names="value"
)

show_colleges.observe(
    render_dashboard,
    names="value"
)

show_removed.observe(
    render_dashboard,
    names="value"
)

apply_button.on_click(apply_removals)

reset_button.on_click(reset_resources)


#### 31. DISPLAY DASHBOARD

refresh_resource_options()

dashboard = widgets.VBox([

    widgets.HTML(
        "<h2>AI Readiness Working Copy</h2>"
    ),

    widgets.HTML(
        f"<b>Reference Year:</b> {REFERENCE_YEAR}<br>"
        f"<b>Published DDI Year:</b> {DDI_YEAR}"
    ),

    widgets.HTML(
        "<b>Geographic Selection</b><br>"
        "Hold Ctrl to select multiple counties. "
        "An empty selection displays all Florida counties."
    ),

    county_selector,

    widgets.HTML(
        "<hr><b>Educational Resource Removal</b><br>"
        "Select individual institutions to remove. "
        "Hold Ctrl to select multiple institutions. "
        "Click Apply Removals before changing filters."
    ),

    resource_search,

    widgets.HTML("<b>Public Libraries</b>"),

    library_selector,

    widgets.HTML("<b>Colleges and Universities</b>"),

    college_selector,

    widgets.HBox([
        apply_button,
        reset_button
    ]),

    widgets.HTML("<hr><b>Map Settings</b>"),

    map_selector,

    opacity_slider,

    show_libraries,

    show_colleges,

    show_removed,

    output
])

display(dashboard)

render_dashboard()

#### 32. GENERATE AND LAUNCH STREAMLIT DASHBOARD

from pathlib import Path
import subprocess
import sys
import webbrowser

# Reuse the model and map functions from this working cell.
working_code = get_ipython().history_manager.input_hist_raw[-1]
model_code = working_code.split("#### 17. STORE REMOVED RESOURCES", 1)[0]
model_code = model_code.replace("import ipywidgets as widgets", "import streamlit as st")
model_code = model_code.replace("from IPython.display import display, clear_output", "from types import SimpleNamespace\nfrom streamlit_folium import st_folium")
model_code = model_code.replace("display(dataset_years)", "")
model_code = model_code.replace("display(\n    baseline_readiness.loc[florida.index]\n    .head()\n    .round(3)\n)", "")
model_code = model_code.replace("#### 1. SET DATASET REFERENCE YEARS", 'st.set_page_config(page_title="AI Readiness Dashboard", layout="wide")\nst.title("AI Readiness Dashboard")\n\n#### 1. SET DATASET REFERENCE YEARS')
scenario_code = working_code.split("#### 23. CALCULATE MODIFIED AI READINESS", 1)[1].split("#### 26. DISPLAY SCENARIO RESULTS", 1)[0]

streamlit_controls = r''' 
#### 17. SELECT COUNTIES AND RESOURCES

if "removed_libraries" not in st.session_state:
    st.session_state.removed_libraries = set()
    st.session_state.removed_colleges = set()

removed_libraries = st.session_state.removed_libraries
removed_colleges = st.session_state.removed_colleges

selected_counties = st.sidebar.multiselect(
    "Counties", list(florida.sort_values("county_name").index),
    format_func=lambda fips: florida.loc[fips, "county_name"]
)

def get_selected_counties():
    return selected_counties or list(florida.index)

resource_search = st.sidebar.text_input("Find a library or college")

if st.sidebar.button("Reset All Resources"):
    removed_libraries.clear()
    removed_colleges.clear()
    for key in list(st.session_state):
        if key.startswith("remove_"):
            del st.session_state[key]

with st.sidebar.form("resource_removal"):
    selected_resources = []
    for dataframe, name_column, removed, label in [
        (libraries, "LIBNAME", removed_libraries, "Public Libraries"),
        (colleges, "INSTNM", removed_colleges, "Colleges and Universities")
    ]:
        subset = dataframe[dataframe["FIPS"].isin(get_selected_counties())]
        subset = subset[subset[name_column].astype(str).str.contains(resource_search, case=False, regex=False)]
        visible_ids = set(subset["RESOURCE_ID"])
        with st.expander(label):
            checked_ids = set()
            with st.container(height=260):
                for _, row in subset.sort_values(name_column).iterrows():
                    resource_id = row["RESOURCE_ID"]
                    if st.checkbox(f"{row[name_column]} - {row['CITY']}", value=resource_id in removed, key="remove_" + resource_id):
                        checked_ids.add(resource_id)
        selected_resources.append((removed, visible_ids, checked_ids))
    if st.form_submit_button("Apply Removals"):
        for removed, visible_ids, checked_ids in selected_resources:
            removed.difference_update(visible_ids)
            removed.update(checked_ids)

#### 20. CREATE MAP CONTROLS

map_selector = SimpleNamespace(value=st.sidebar.selectbox("Map Layer", ["Simulated Readiness", "Baseline Readiness", "Readiness Change", "Published DDI", "Average Literacy (Scaled)"]))
opacity_slider = SimpleNamespace(value=st.sidebar.slider("Opacity", 0.0, 1.0, 0.7))
show_libraries = SimpleNamespace(value=st.sidebar.checkbox("Show Public Libraries", True))
show_colleges = SimpleNamespace(value=st.sidebar.checkbox("Show Colleges and Universities", True))
show_removed = SimpleNamespace(value=st.sidebar.checkbox("Show Removed Resources", False))
'''

streamlit_results = r'''
#### 26. DISPLAY SCENARIO RESULTS

results, active_libraries, active_colleges = calculate_scenario()
selected_results = results.loc[get_selected_counties()]
selected_baseline = selected_results["Baseline Readiness"].mean()
selected_modified = selected_results["Simulated Readiness"].mean()
readiness_change = selected_modified - selected_baseline
st.caption(f"2024-centered assessment | Published DDI: {DDI_YEAR} | {university_method}")
st.caption("Accessibility estimates are approximate. Published DDI remains unchanged.")

#### 27. INTERACTIVE MAP

m = create_map(results, active_libraries, active_colleges)
st_folium(m, height=650, use_container_width=True, returned_objects=[])

#### 28. SCENARIO SUMMARY

with st.container(border=True):
    st.subheader("Scenario Summary")
    st.write(str(selected_results["County"].iloc[0]) if len(selected_results) == 1 else f"{len(selected_results)} counties — unweighted county means")
    st.caption(f"{selected_results['Removed Colleges'].sum():,} colleges and {selected_results['Removed Libraries'].sum():,} libraries removed in selected counties")
    for label, score in [("Baseline AI Readiness", selected_baseline), ("Simulated AI Readiness", selected_modified)]:
        st.metric(label, f"{score:.3f} / 100", delta=f"{readiness_change:+.3f} points" if label.startswith("Simulated") else None)
        if np.isfinite(score):
            st.progress(float(np.clip(score / 100, 0, 1)))
    for resource in ["University", "Library"]:
        st.divider()
        st.write(f"**Estimated distance to nearest {resource.lower()}**")
        before = selected_results[f"Baseline {resource} Distance"].mean()
        after = selected_results[f"Modified {resource} Distance"].mean()
        left, right = st.columns(2)
        left.metric("Before removal", f"{before:.2f} km")
        right.metric("After removal", f"{after:.2f} km")
        if np.isfinite(before) and np.isfinite(after) and before > 0:
            change = (after / before - 1) * 100
            st.caption(f"Distance change: {change:+.1f}%")
    st.divider()
    st.metric(f"Published DDI ({DDI_YEAR}) — unchanged", f"{selected_results['Published DDI'].mean():.2f}")

#### 29. GRAPHS AND DOCUMENTATION

scenario_tab, components_tab, data_tab, readme_tab = st.tabs([
    "Scenario Analysis", "Model Breakdown", "County Data", "README"
])
with scenario_tab:
    st.subheader("Baseline vs simulated readiness")
    st.bar_chart(selected_results.set_index("County")[["Baseline Readiness", "Simulated Readiness"]])
    for resource in ["University", "Library"]:
        st.subheader(f"{resource} accessibility (km)")
        st.bar_chart(selected_results.set_index("County")[[f"Baseline {resource} Distance", f"Modified {resource} Distance"]].replace([np.inf, -np.inf], np.nan))
    st.subheader("Readiness change across all counties")
    st.caption("Includes neighboring counties, even when they are not selected.")
    st.bar_chart(results.sort_values("Readiness Change").set_index("County")[["Readiness Change"]])
with components_tab:
    st.subheader("Four equally weighted components")
    component_names = ["Infrastructure", "Socioeconomic", "Library", "University"]
    component_scores = pd.DataFrame({
        "Baseline": [selected_results["Baseline " + name].mean() for name in component_names],
        "Simulated": [selected_results["Simulated " + name].mean() for name in component_names],
        "Weight (%)": [25] * 4
    }, index=component_names)
    st.bar_chart(component_scores[["Baseline", "Simulated"]])
    st.dataframe(component_scores.round(3))
    st.caption("The weighted composite is converted to a national percentile; component changes do not directly equal final percentile changes.")
with data_tab:
    st.dataframe(selected_results.round(3))
    st.download_button("Download selected results", selected_results.to_csv(), "readiness_results.csv")
    st.download_button("Download all county results", results.to_csv(), "all_county_results.csv")
with readme_tab:
    st.header("README — AI Readiness Dashboard")
    st.markdown("""### Purpose
Explore county-level AI readiness and estimated changes in educational resource accessibility.

### How to use the dashboard
Select counties, select facilities in the sidebar, and click Apply Removals. Reset All Resources restores the baseline. Map visibility controls do not remove facilities. Graphs and the summary update after applying removals.

### Methodology
The index combines reversed DDI infrastructure and socioeconomic percentiles, library distance and availability, and research university accessibility. Each component receives 25% weight. The composite is ranked against a fixed national baseline. Published DDI measures digital divide (higher is worse); readiness is a percentile (higher is better).

### Limitations
This is a 2024-centered assessment, not a strictly 2024 dataset. Year settings document source vintages and do not automatically filter data. Scenario distances use representative county points and straight-line distances, not population-weighted travel distances. Library density uses households as a proxy. Accessibility changes use local proxy ranks to adjust national baseline components. Results are not causal estimates or forecasts. University classification may use a proxy when research classifications are unavailable.

### Sources
- [Purdue Digital Divide Index](https://pcrd.purdue.edu/)
- [ACS](https://www.census.gov/programs-surveys/acs)
- [FCC National Broadband Map](https://broadbandmap.fcc.gov/)
- [IMLS Public Libraries Survey](https://www.imls.gov/research-evaluation/data-collection/public-libraries-survey)
- [IPEDS](https://nces.ed.gov/ipeds/)
- [PIAAC](https://nces.ed.gov/surveys/piaac/)
- [Census BTOS](https://www.census.gov/hfp/btos/)
- [Census cartographic boundaries](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html)
""")
    st.dataframe(dataset_years, hide_index=True)
    st.caption("BTOS: 2023–2026 context; not a direct input to the four-component scenario score.")
    st.write("University method:", university_method)
'''

app_code = model_code + streamlit_controls + "\n#### 23. CALCULATE MODIFIED AI READINESS\n" + scenario_code + streamlit_results
compile(app_code, "app.py", "exec")
dashboard_path = Path(r"C:\Users\count\Desktop\CAPSTONE\AI_Readiness_Dashboard\app.py")
if dashboard_path.exists():
    dashboard_path.with_suffix(".py.bak").write_bytes(dashboard_path.read_bytes())
dashboard_path.write_text(app_code, encoding="utf-8")

# Restart the dashboard if this cell already launched it.
if "streamlit_process" in globals() and streamlit_process.poll() is None:
    streamlit_process.terminate()
    streamlit_process.wait(timeout=10)

streamlit_process = subprocess.Popen([
    sys.executable, "-m", "streamlit", "run", str(dashboard_path),
    "--server.headless=true", "--server.port=8502"
], cwd=str(dashboard_path.parent))
webbrowser.open("http://localhost:8502")
print("Updated dashboard: http://localhost:8502")
