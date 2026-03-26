from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyvista as pv
import streamlit as st
from pyvista import examples

st.set_page_config(
    page_title="Anatomy Explorer 3D",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

pv.OFF_SCREEN = True
pv.global_theme.smooth_shading = True
pv.global_theme.window_size = [1100, 850]


ANATOMY_INFO: Dict[str, str] = {
    "heart": "Muscular pump that circulates blood through the systemic and pulmonary circuits.",
    "aorta": "Largest artery in the body, carrying oxygenated blood from the heart to the rest of the body.",
    "pulmonary_artery": "Carries deoxygenated blood from the right ventricle to the lungs.",
    "superior_vena_cava": "Returns deoxygenated blood from the head, neck, and upper body to the heart.",
    "inferior_vena_cava": "Returns deoxygenated blood from the lower body to the heart.",
    "liver": "Large metabolic organ involved in detoxification, nutrient processing, and bile production.",
    "spleen": "Filters blood, recycles old red blood cells, and supports immune function.",
    "pancreas": "Produces digestive enzymes and hormones such as insulin and glucagon.",
    "stomach": "Expands to store food and begins digestion with acid and enzymes.",
    "duodenum": "First part of the small intestine where stomach contents mix with bile and pancreatic enzymes.",
    "small_bowel": "Main site of nutrient absorption in the digestive tract.",
    "colon": "Absorbs water and electrolytes and forms stool.",
    "esophagus": "Muscular tube carrying food from the throat to the stomach.",
    "gallbladder": "Stores and concentrates bile for fat digestion.",
    "trachea": "Airway connecting the larynx to the bronchi.",
    "lung_upper_lobe_left": "Upper lobe of the left lung, involved in gas exchange.",
    "lung_lower_lobe_left": "Lower lobe of the left lung, involved in gas exchange.",
    "lung_upper_lobe_right": "Upper lobe of the right lung, involved in gas exchange.",
    "lung_middle_lobe_right": "Middle lobe of the right lung, involved in gas exchange.",
    "lung_lower_lobe_right": "Lower lobe of the right lung, involved in gas exchange.",
    "kidney_left": "Filters blood, regulates fluid balance, and produces urine.",
    "kidney_right": "Filters blood, regulates fluid balance, and produces urine.",
    "urinary_bladder": "Stores urine before excretion.",
    "adrenal_gland_left": "Endocrine gland that produces stress and metabolic hormones.",
    "adrenal_gland_right": "Endocrine gland that produces stress and metabolic hormones.",
    "thyroid_gland": "Endocrine gland that regulates metabolic rate through thyroid hormones.",
    "brain": "Central control organ for cognition, sensation, and motor function.",
    "vertebrae_L1": "Lumbar vertebra that supports body weight and protects spinal structures.",
    "vertebrae_L2": "Lumbar vertebra that supports body weight and protects spinal structures.",
    "vertebrae_L3": "Lumbar vertebra that supports body weight and protects spinal structures.",
    "vertebrae_L4": "Lumbar vertebra that supports body weight and protects spinal structures.",
    "vertebrae_L5": "Lumbar vertebra that supports body weight and protects spinal structures.",
}

CATEGORY_PRESETS: Dict[str, List[str]] = {
    "Cardiovascular": [
        "heart",
        "aorta",
        "pulmonary_artery",
        "superior_vena_cava",
        "inferior_vena_cava",
        "portal_vein_and_splenic_vein",
    ],
    "Respiratory": [
        "trachea",
        "lung_upper_lobe_left",
        "lung_lower_lobe_left",
        "lung_upper_lobe_right",
        "lung_middle_lobe_right",
        "lung_lower_lobe_right",
    ],
    "Digestive": [
        "liver",
        "spleen",
        "stomach",
        "pancreas",
        "duodenum",
        "small_bowel",
        "colon",
        "gallbladder",
        "esophagus",
    ],
    "Urinary / Endocrine": [
        "kidney_left",
        "kidney_right",
        "urinary_bladder",
        "adrenal_gland_left",
        "adrenal_gland_right",
    ],
    "Spine": [
        "vertebrae_C1",
        "vertebrae_C2",
        "vertebrae_C3",
        "vertebrae_C4",
        "vertebrae_C5",
        "vertebrae_C6",
        "vertebrae_C7",
        "vertebrae_T1",
        "vertebrae_T2",
        "vertebrae_T3",
        "vertebrae_T4",
        "vertebrae_T5",
        "vertebrae_T6",
        "vertebrae_T7",
        "vertebrae_T8",
        "vertebrae_T9",
        "vertebrae_T10",
        "vertebrae_T11",
        "vertebrae_T12",
        "vertebrae_L1",
        "vertebrae_L2",
        "vertebrae_L3",
        "vertebrae_L4",
        "vertebrae_L5",
    ],
}

WINDOW_PRESETS = {
    "Soft tissue": {"cmap": "gray", "clim": (-180, 350), "opacity": "sigmoid_6"},
    "Bone": {"cmap": "bone", "clim": (150, 1500), "opacity": "sigmoid_7"},
    "Lung": {"cmap": "gray", "clim": (-1000, 200), "opacity": "sigmoid_5"},
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {padding-top: 1.3rem; padding-bottom: 1rem;}
            .metric-card {
                background: linear-gradient(145deg, rgba(22,26,36,.95), rgba(34,39,54,.88));
                border: 1px solid rgba(255,255,255,.08);
                border-radius: 18px;
                padding: 1rem 1.1rem;
                box-shadow: 0 10px 30px rgba(0,0,0,.15);
            }
            .hero {
                padding: 1.1rem 1.25rem;
                border-radius: 22px;
                background: radial-gradient(circle at top left, rgba(88,101,242,.24), rgba(17,21,31,.95));
                border: 1px solid rgba(255,255,255,.08);
                margin-bottom: 1rem;
            }
            .small-note {opacity: .82; font-size: .92rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=True)
def load_dataset(subject: str, high_resolution: bool):
    if subject == "Male":
        return examples.download_whole_body_ct_male(high_resolution=high_resolution)
    return examples.download_whole_body_ct_female(high_resolution=high_resolution)


@st.cache_data(show_spinner=False)
def get_image_array(values: np.ndarray, dimensions: Tuple[int, int, int]) -> np.ndarray:
    arr = np.asarray(values)
    dims = np.array(dimensions)
    if arr.size == int(np.prod(dims)):
        shape = tuple(int(x) for x in dims)
    elif np.all(dims > 1) and arr.size == int(np.prod(dims - 1)):
        shape = tuple(int(x) for x in dims - 1)
    else:
        raise ValueError(f"Could not reshape array of size {arr.size} into dimensions {dimensions}")
    return arr.reshape(shape, order="F")


@st.cache_data(show_spinner=False)
def organ_mask_array(dataset_key: str, subject: str, high_resolution: bool, organ: str) -> np.ndarray:
    dataset = load_dataset(subject, high_resolution)
    seg = dataset["segmentations"][organ]
    return get_image_array(seg.active_scalars, tuple(int(v) for v in seg.dimensions))


@st.cache_data(show_spinner=False)
def ct_array(subject: str, high_resolution: bool) -> np.ndarray:
    dataset = load_dataset(subject, high_resolution)
    ct = dataset["ct"]
    return get_image_array(ct.active_scalars, tuple(int(v) for v in ct.dimensions))


@st.cache_resource(show_spinner=False)
def organ_surface(subject: str, high_resolution: bool, organ: str, smooth_iters: int):
    dataset = load_dataset(subject, high_resolution)
    seg = dataset["segmentations"][organ]
    mesh = seg.contour([0.5]).triangulate().clean()
    if mesh.n_points == 0:
        return mesh
    if smooth_iters > 0:
        try:
            mesh = mesh.smooth(
                n_iter=smooth_iters,
                relaxation_factor=0.08,
                feature_smoothing=False,
                boundary_smoothing=False,
            )
        except Exception:
            pass
    return mesh.clean()



def available_organs(dataset) -> List[str]:
    return list(dataset["segmentations"].keys())



def pretty_name(name: str) -> str:
    return name.replace("_", " ").title()



def rgb_to_unit(rgb: Iterable[int]) -> Tuple[float, float, float]:
    arr = np.asarray(list(rgb), dtype=float) / 255.0
    return tuple(float(x) for x in arr[:3])



def organ_description(organ: str) -> str:
    if organ in ANATOMY_INFO:
        return ANATOMY_INFO[organ]
    if "artery" in organ:
        return "Arterial blood vessel transporting oxygenated blood away from the heart in most systemic circuits."
    if "vein" in organ:
        return "Venous blood vessel returning blood toward the heart."
    if "vertebrae" in organ:
        return "Part of the vertebral column supporting the trunk and protecting neural structures."
    if "rib" in organ:
        return "Thoracic bone forming the rib cage and protecting chest organs."
    if "lung" in organ:
        return "Pulmonary structure responsible for gas exchange."
    return f"3D anatomical structure: {pretty_name(organ)}."



def align_arrays(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    min_shape = tuple(min(x, y) for x, y in zip(a.shape, b.shape))
    slices = tuple(slice(0, n) for n in min_shape)
    return a[slices], b[slices]



def make_overlay_image(
    ct_slice: np.ndarray,
    mask_slice: np.ndarray,
    organ_rgb: Tuple[int, int, int],
) -> np.ndarray:
    ct_slice = np.asarray(ct_slice, dtype=float)
    lo, hi = np.percentile(ct_slice, [2, 98])
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((ct_slice - lo) / (hi - lo), 0, 1)
    gray = (norm * 255).astype(np.uint8)
    rgb = np.dstack([gray, gray, gray])

    color = np.array(organ_rgb, dtype=np.uint8)
    mask = mask_slice.astype(bool)
    if mask.any():
        rgb[mask] = ((0.35 * rgb[mask]) + (0.65 * color)).astype(np.uint8)
    return np.flipud(np.transpose(rgb, (1, 0, 2)))



def organ_slices(subject: str, high_resolution: bool, organ: str, organ_rgb: Tuple[int, int, int]):
    ct = ct_array(subject, high_resolution)
    mask = organ_mask_array("seg", subject, high_resolution, organ)
    ct, mask = align_arrays(ct, mask)
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return None

    center = coords.mean(axis=0).round().astype(int)
    x, y, z = [int(v) for v in center]

    axial = make_overlay_image(ct[:, :, z], mask[:, :, z], organ_rgb)
    coronal = make_overlay_image(ct[:, y, :], mask[:, y, :], organ_rgb)
    sagittal = make_overlay_image(ct[x, :, :], mask[x, :, :], organ_rgb)

    return {
        "Axial": axial,
        "Coronal": coronal,
        "Sagittal": sagittal,
        "center": (x, y, z),
    }



def clip_mesh(mesh, clip_mode: str, axis: str, plane_frac: float, box_frac: Tuple[float, float, float], invert: bool):
    if mesh.n_points == 0:
        return mesh

    if clip_mode == "Plane":
        axis_idx = {"X": 0, "Y": 1, "Z": 2}[axis]
        normal = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis]
        bounds = mesh.bounds
        origin = [mesh.center[0], mesh.center[1], mesh.center[2]]
        low = bounds[axis_idx * 2]
        high = bounds[axis_idx * 2 + 1]
        origin[axis_idx] = low + plane_frac * (high - low)
        return mesh.clip(normal=normal, origin=origin, invert=invert)

    if clip_mode == "Box":
        cx, cy, cz = mesh.center
        bx = (mesh.bounds[1] - mesh.bounds[0]) * box_frac[0] / 2.0
        by = (mesh.bounds[3] - mesh.bounds[2]) * box_frac[1] / 2.0
        bz = (mesh.bounds[5] - mesh.bounds[4]) * box_frac[2] / 2.0
        bounds = [cx - bx, cx + bx, cy - by, cy + by, cz - bz, cz + bz]
        return mesh.clip_box(bounds=bounds, invert=invert)

    return mesh



def clip_volume(volume, clip_mode: str, axis: str, plane_frac: float, box_frac: Tuple[float, float, float], invert: bool):
    if clip_mode == "Plane":
        axis_idx = {"X": 0, "Y": 1, "Z": 2}[axis]
        normal = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis]
        bounds = volume.bounds
        center = list(volume.center)
        low = bounds[axis_idx * 2]
        high = bounds[axis_idx * 2 + 1]
        center[axis_idx] = low + plane_frac * (high - low)
        return volume.clip(normal=normal, origin=center, invert=invert)

    if clip_mode == "Box":
        cx, cy, cz = volume.center
        bx = (volume.bounds[1] - volume.bounds[0]) * box_frac[0] / 2.0
        by = (volume.bounds[3] - volume.bounds[2]) * box_frac[1] / 2.0
        bz = (volume.bounds[5] - volume.bounds[4]) * box_frac[2] / 2.0
        bounds = [cx - bx, cx + bx, cy - by, cy + by, cz - bz, cz + bz]
        return volume.clip_box(bounds=bounds, invert=invert)

    return volume



def explode_mesh(mesh, body_center: Tuple[float, float, float], amount_mm: float):
    if amount_mm <= 0 or mesh.n_points == 0:
        return mesh
    vector = np.asarray(mesh.center) - np.asarray(body_center)
    norm = np.linalg.norm(vector)
    if norm < 1e-6:
        vector = np.array([0.0, 0.0, 1.0])
        norm = 1.0
    direction = vector / norm
    return mesh.translate(direction * amount_mm, inplace=False)



def organ_metrics(dataset, subject: str, high_resolution: bool, organ: str, mesh) -> Dict[str, float]:
    mask = organ_mask_array("seg", subject, high_resolution, organ)
    ct = ct_array(subject, high_resolution)
    ct, mask = align_arrays(ct, mask)

    seg = dataset["segmentations"][organ]
    voxel_count = int((mask > 0).sum())
    voxel_volume_mm3 = float(np.prod(seg.spacing))
    volume_ml = voxel_count * voxel_volume_mm3 / 1000.0
    values = ct[mask > 0]

    return {
        "Structure": pretty_name(organ),
        "Label": organ,
        "Volume (mL)": round(volume_ml, 2),
        "Voxels": voxel_count,
        "Surface area (mm²)": round(float(mesh.area) if mesh.n_points else 0.0, 2),
        "HU mean": round(float(values.mean()) if values.size else 0.0, 2),
        "HU std": round(float(values.std()) if values.size else 0.0, 2),
        "Points": int(mesh.n_points),
    }



def maybe_decimate(mesh, target_reduction: float = 0.0):
    if mesh.n_points == 0:
        return mesh
    try:
        if mesh.n_cells > 120_000:
            reduction = max(target_reduction, 0.55)
            return mesh.decimate_pro(reduction).clean()
        if mesh.n_cells > 60_000:
            reduction = max(target_reduction, 0.35)
            return mesh.decimate_pro(reduction).clean()
    except Exception:
        pass
    return mesh


@st.cache_resource(show_spinner=False)
def body_context_surface(subject: str, high_resolution: bool, mode: str):
    dataset = load_dataset(subject, high_resolution)
    ct = dataset["ct"]
    contour_value = {
        "Soft tissue": -300,
        "Bone": 250,
        "Lung": -700,
    }.get(mode, -300)

    try:
        mesh = ct.contour([contour_value]).triangulate().clean()
    except Exception:
        mesh = ct.threshold(contour_value).extract_surface().triangulate().clean()

    if mesh.n_points == 0:
        return mesh

    try:
        mesh = mesh.smooth(n_iter=20, relaxation_factor=0.08)
    except Exception:
        pass

    return maybe_decimate(mesh, target_reduction=0.55)



def mesh_to_plotly_trace(mesh, color_rgb: Tuple[int, int, int], opacity: float, name: str, hover_text: str | None = None):
    mesh = mesh.triangulate().clean()
    mesh = maybe_decimate(mesh)
    if mesh.n_points == 0 or mesh.n_cells == 0:
        return None

    faces = np.asarray(mesh.faces)
    if faces.size == 0:
        return None

    faces = faces.reshape(-1, 4)
    points = np.asarray(mesh.points)
    if points.size == 0:
        return None

    r, g, b = color_rgb
    hovertemplate = hover_text or name
    return go.Mesh3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        i=faces[:, 1],
        j=faces[:, 2],
        k=faces[:, 3],
        color=f"rgb({r},{g},{b})",
        opacity=opacity,
        name=name,
        hovertemplate=f"<b>{hovertemplate}</b><extra></extra>",
        flatshading=False,
        lighting=dict(ambient=0.45, diffuse=0.85, specular=0.25, roughness=0.45, fresnel=0.08),
        lightposition=dict(x=1200, y=900, z=1600),
    )



def render_scene(
    dataset,
    subject: str,
    high_resolution: bool,
    selected: List[str],
    focus_organ: str,
    show_ct: bool,
    window_preset: str,
    organ_opacity: float,
    ct_style_opacity: float,
    smooth_iters: int,
    show_labels: bool,
    explode_amount: float,
    clip_mode: str,
    axis: str,
    plane_frac: float,
    box_frac: Tuple[float, float, float],
    invert: bool,
    ghost_unfocused: bool,
):
    fig = go.Figure()
    colors = dataset.user_dict.get("names_to_colors", {})
    ct = dataset["ct"]
    body_center = ct.center

    if show_ct:
        context_mesh = body_context_surface(subject, high_resolution, window_preset).copy(deep=True)
        context_mesh = clip_mesh(context_mesh, clip_mode, axis, plane_frac, box_frac, invert)
        if context_mesh.n_points:
            context_color = {
                "Soft tissue": (160, 172, 190),
                "Bone": (230, 232, 238),
                "Lung": (120, 155, 185),
            }.get(window_preset, (160, 172, 190))
            trace = mesh_to_plotly_trace(
                context_mesh,
                context_color,
                max(0.03, min(ct_style_opacity, 0.38)),
                f"{window_preset} context",
                hover_text=f"{window_preset} context shell",
            )
            if trace is not None:
                fig.add_trace(trace)

    label_points = []
    label_names = []

    for organ in selected:
        mesh = organ_surface(subject, high_resolution, organ, smooth_iters).copy(deep=True)
        mesh = clip_mesh(mesh, clip_mode, axis, plane_frac, box_frac, invert)
        mesh = explode_mesh(mesh, body_center, explode_amount)
        if mesh.n_points == 0:
            continue

        organ_color = tuple(int(v) for v in colors.get(organ, (240, 90, 90))[:3])
        opacity = organ_opacity
        if ghost_unfocused and focus_organ and organ != focus_organ:
            opacity = min(organ_opacity, 0.14)
        elif organ == focus_organ:
            opacity = min(1.0, max(opacity, 0.92))

        trace = mesh_to_plotly_trace(
            mesh,
            organ_color,
            opacity,
            pretty_name(organ),
            hover_text=f"{pretty_name(organ)}<br>{organ_description(organ)}",
        )
        if trace is not None:
            fig.add_trace(trace)

        if show_labels and len(selected) <= 10:
            label_points.append(mesh.center)
            label_names.append(pretty_name(organ))

    if label_points:
        arr = np.asarray(label_points)
        fig.add_trace(
            go.Scatter3d(
                x=arr[:, 0],
                y=arr[:, 1],
                z=arr[:, 2],
                mode="markers+text",
                text=label_names,
                textposition="top center",
                marker=dict(size=4, color="white", opacity=0.9),
                textfont=dict(color="white", size=12),
                hoverinfo="skip",
                showlegend=False,
                name="Labels",
            )
        )

    fig.update_layout(
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(14,17,23,0.55)",
            font=dict(color="white"),
        ),
        scene=dict(
            bgcolor="#0E1117",
            aspectmode="data",
            xaxis=dict(visible=False, showbackground=False),
            yaxis=dict(visible=False, showbackground=False),
            zaxis=dict(visible=False, showbackground=False),
            camera=dict(
                up=dict(x=0, y=0, z=1),
                eye=dict(x=1.45, y=-1.7, z=0.95),
                center=dict(x=0, y=0, z=0),
            ),
        ),
    )
    return fig



def render_plotter_in_streamlit(fig, key: str = "anatomy-viewer", height: int = 760) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key,
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "modeBarButtonsToRemove": ["lasso3d", "select2d", "zoomIn2d", "zoomOut2d"],
        },
    )


def sidebar_controls(dataset):
    all_organs = available_organs(dataset)
    st.sidebar.header("Controls")

    preset = st.sidebar.selectbox(
        "Quick preset",
        ["Custom"] + list(CATEGORY_PRESETS.keys()),
        index=0,
    )

    default_organs = ["heart", "aorta", "liver", "spleen"]
    if preset != "Custom":
        default_organs = [x for x in CATEGORY_PRESETS[preset] if x in all_organs]

    selected = st.sidebar.multiselect(
        "Structures",
        options=all_organs,
        default=[x for x in default_organs if x in all_organs],
    )
    if not selected:
        selected = [x for x in ["heart", "liver"] if x in all_organs][:1] or all_organs[:1]

    focus_organ = st.sidebar.selectbox("Focus structure", selected, index=0)

    st.sidebar.subheader("Visualization")
    show_ct = st.sidebar.toggle("Show CT volume context", value=True)
    window_preset = st.sidebar.selectbox("CT preset", list(WINDOW_PRESETS.keys()), index=0)
    organ_opacity = st.sidebar.slider("Organ opacity", 0.05, 1.0, 0.85, 0.05)
    ct_style_opacity = st.sidebar.slider("CT global opacity", 0.02, 1.0, 0.10, 0.02)
    smooth_iters = st.sidebar.slider("Surface smoothing", 0, 60, 18, 2)
    explode_amount = st.sidebar.slider("Explode structures (mm)", 0, 100, 0, 2)
    ghost_unfocused = st.sidebar.toggle("Ghost non-focused organs", value=True)
    show_labels = st.sidebar.toggle("Show structure labels", value=True)

    st.sidebar.subheader("Dissection / clipping")
    clip_mode = st.sidebar.radio("Clip mode", ["None", "Plane", "Box"])
    axis = "X"
    plane_frac = 0.5
    box_frac = (0.70, 0.70, 0.70)
    invert = False

    if clip_mode == "Plane":
        axis = st.sidebar.selectbox("Plane axis", ["X", "Y", "Z"], index=0)
        plane_frac = st.sidebar.slider("Plane position", 0.02, 0.98, 0.5, 0.02)
        invert = st.sidebar.toggle("Invert plane clip", value=False)
    elif clip_mode == "Box":
        bx = st.sidebar.slider("Box width (%)", 10, 100, 72, 2) / 100.0
        by = st.sidebar.slider("Box depth (%)", 10, 100, 72, 2) / 100.0
        bz = st.sidebar.slider("Box height (%)", 10, 100, 72, 2) / 100.0
        box_frac = (bx, by, bz)
        invert = st.sidebar.toggle("Invert box clip", value=False)

    return {
        "selected": selected,
        "focus_organ": focus_organ,
        "show_ct": show_ct,
        "window_preset": window_preset,
        "organ_opacity": organ_opacity,
        "ct_style_opacity": ct_style_opacity,
        "smooth_iters": smooth_iters,
        "explode_amount": explode_amount,
        "ghost_unfocused": ghost_unfocused,
        "show_labels": show_labels,
        "clip_mode": clip_mode,
        "axis": axis,
        "plane_frac": plane_frac,
        "box_frac": box_frac,
        "invert": invert,
    }



def main() -> None:
    inject_css()

    st.markdown(
        """
        <div class="hero">
            <h1 style="margin:0 0 .25rem 0;">🫀 Anatomy Explorer 3D</h1>
            <div style="font-size:1.05rem; margin-bottom:.35rem;">Interactive whole-body CT + segmented anatomy viewer with clipping, exploded views, organ stats, and slice overlays.</div>
            <div class="small-note">Educational demo only — not for diagnosis or clinical decision-making.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_left, top_right = st.columns([1.15, 1])
    with top_left:
        subject = st.selectbox("Subject", ["Male", "Female"], index=0)
    with top_right:
        high_resolution = st.toggle("High-resolution dataset", value=False)

    with st.spinner("Loading anatomy dataset..."):
        dataset = load_dataset(subject, high_resolution)

    controls = sidebar_controls(dataset)
    colors = dataset.user_dict.get("names_to_colors", {})

    view_col, info_col = st.columns([1.9, 1.1], gap="large")

    with view_col:
        with st.spinner("Building 3D scene..."):
            plotter = render_scene(
                dataset=dataset,
                subject=subject,
                high_resolution=high_resolution,
                selected=controls["selected"],
                focus_organ=controls["focus_organ"],
                show_ct=controls["show_ct"],
                window_preset=controls["window_preset"],
                organ_opacity=controls["organ_opacity"],
                ct_style_opacity=controls["ct_style_opacity"],
                smooth_iters=controls["smooth_iters"],
                show_labels=controls["show_labels"],
                explode_amount=controls["explode_amount"],
                clip_mode=controls["clip_mode"],
                axis=controls["axis"],
                plane_frac=controls["plane_frac"],
                box_frac=controls["box_frac"],
                invert=controls["invert"],
                ghost_unfocused=controls["ghost_unfocused"],
            )
        render_plotter_in_streamlit(plotter, key="anatomy-viewer")

    focus_mesh = organ_surface(subject, high_resolution, controls["focus_organ"], controls["smooth_iters"])
    metrics = []
    for organ in controls["selected"]:
        mesh = organ_surface(subject, high_resolution, organ, controls["smooth_iters"])
        metrics.append(organ_metrics(dataset, subject, high_resolution, organ, mesh))
    metrics_df = pd.DataFrame(metrics).sort_values("Volume (mL)", ascending=False)

    with info_col:
        organ = controls["focus_organ"]
        color = tuple(colors.get(organ, (240, 90, 90)))
        slices = organ_slices(subject, high_resolution, organ, color)
        focus_row = metrics_df.loc[metrics_df["Label"] == organ].iloc[0]

        st.markdown("### Focus structure")
        st.markdown(f"**{pretty_name(organ)}**")
        st.caption(organ_description(organ))

        a, b = st.columns(2)
        a.metric("Volume", f"{focus_row['Volume (mL)']:.2f} mL")
        b.metric("Surface area", f"{focus_row['Surface area (mm²)']:.0f} mm²")
        c, d = st.columns(2)
        c.metric("Mean HU", f"{focus_row['HU mean']:.1f}")
        d.metric("Points", f"{int(focus_row['Points']):,}")

        st.markdown("### Structure comparison")
        chart_df = metrics_df.set_index("Structure")[["Volume (mL)"]]
        st.bar_chart(chart_df)
        st.dataframe(
            metrics_df[["Structure", "Volume (mL)", "Surface area (mm²)", "HU mean"]],
            use_container_width=True,
            hide_index=True,
        )

    tabs = st.tabs(["Slices", "Histogram", "About this dataset"])

    with tabs[0]:
        if slices:
            img_cols = st.columns(3)
            for col, (name, image) in zip(img_cols, [("Axial", slices["Axial"]), ("Coronal", slices["Coronal"]), ("Sagittal", slices["Sagittal"])]):
                with col:
                    st.markdown(f"**{name} view**")
                    st.image(image, use_container_width=True)
            st.caption(f"Approximate structure center voxel: {slices['center']}")
        else:
            st.info("No slice preview is available for the current structure.")

    with tabs[1]:
        ct = ct_array(subject, high_resolution)
        mask = organ_mask_array("seg", subject, high_resolution, controls["focus_organ"])
        ct, mask = align_arrays(ct, mask)
        values = ct[mask > 0]
        if values.size:
            hist, edges = np.histogram(values, bins=60)
            centers = (edges[:-1] + edges[1:]) / 2.0
            hist_df = pd.DataFrame({"HU": centers, "Voxel count": hist})
            st.line_chart(hist_df, x="HU", y="Voxel count")
        else:
            st.info("No histogram available for the current structure.")

    with tabs[2]:
        st.markdown(
            f"""
            - Subject: **{subject}**
            - Dataset resolution: **{'high' if high_resolution else 'downsampled'}**
            - Structures currently selected: **{len(controls['selected'])}**
            - Clip mode: **{controls['clip_mode']}**
            - This viewer uses a whole-body CT dataset with pre-segmented anatomical structures from PyVista example data.
            - The app combines surface extraction, CT context rendering, organ-level metrics, and orthogonal slice overlays.
            """
        )


if __name__ == "__main__":
    main()
