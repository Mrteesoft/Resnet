"""One-page Streamlit research prototype, no clinical deployment."""
import logging
import os
from pathlib import Path

import streamlit as st
from prototype_core import (MAX_BYTES, MODELS, MODEL_LABELS, DISCLAIMER,
                            ImageValidationError, decode_image, file_digest)
from prototype_client import WorkerClient

st.set_page_config(page_title="Glaucoma Screening Research",layout="wide",
                   page_icon="🔬",initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {max-width: 1080px; padding-top: 2rem; padding-bottom: 2.5rem;}
h1 {letter-spacing:-0.035em; font-size:2.05rem !important;}
h2 {letter-spacing:-0.025em; font-size:1.35rem !important;}
[data-testid="stMetricValue"] {font-size:1.6rem;}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #87a5aa;border-radius:12px;}
</style>
""",unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_engine(python, store, threads):
    # Only the subprocess adapter and its lock are globally cached.
    return WorkerClient(python, store, threads)

def reset_session():
    for key in ("analysis_result","analysis_digest","current_digest","analysis_error","overlay_choice"):
        st.session_state.pop(key,None)
    st.session_state["uploader_generation"]=st.session_state.get("uploader_generation",0)+1

def clear_analysis():
    for key in ("analysis_result","analysis_digest","analysis_error","overlay_choice"):
        st.session_state.pop(key,None)

store=os.environ.get("RESNET_PROTOTYPE_STORE",str(Path(__file__).parent/"model_store"))
threads=int(os.environ.get("RESNET_PROTOTYPE_THREADS","4"))
worker_python=os.environ.get("RESNET_PROTOTYPE_PYTHON","/opt/resnet-cpu/.venv/bin/python")

st.title("Glaucoma screening")
st.caption("Explainable ensemble • ResNet50, DenseNet121 and EfficientNet-B0")
st.info(DISCLAIMER,icon="ℹ️")

if "uploader_generation" not in st.session_state:
    st.session_state["uploader_generation"]=0

left,right=st.columns([0.9,1.15],gap="large")
with left:
    st.subheader("Retinal image")
    with st.container(border=True):
        upload=st.file_uploader("Upload fundus photograph (JPEG or PNG)",type=["jpg","jpeg","png"],
                                accept_multiple_files=False,key=f"upload_{st.session_state.uploader_generation}",
                                help="10 MB max. At least 128 × 128 pixels; at most 20 megapixels. Use authorized research images only.")
        image=None
        digest=None
        if upload is not None:
            try:
                if upload.size>MAX_BYTES:
                    raise ImageValidationError("Choose an image up to 10 MB.")
                data=upload.getvalue()
                image=decode_image(data)
                digest=file_digest(data)
                del data
                st.caption(f"Decoded image · {image.width} × {image.height} pixels")
                # This preview is metadata-free and deliberately downscaled.
                preview=image.copy()
                preview.thumbnail((640,640))
                st.image(preview,width="stretch")
            except ImageValidationError as exc:
                st.error(str(exc),icon="⚠️")
            except Exception:
                logging.getLogger("prototype").warning("Unexpected image decode failure")
                st.error("The image could not be opened. Choose another research image.")
        if digest!=st.session_state.get("current_digest"):
            clear_analysis()
            st.session_state["current_digest"]=digest
        if image is None:
            st.caption("Choose an optic-disc-centered color fundus photograph. File validation cannot establish retinal image quality or authenticity.")
        run=st.button("Analyse image",type="primary",disabled=image is None,width="stretch")
        st.button("Clear session",on_click=reset_session,disabled=upload is None,width="stretch")
        st.caption("Uploads and analysis stay in session memory; the application does not write images or results to disk.")

    if run and image is not None:
        clear_analysis()
        try:
            with st.spinner("Analysing with the three trained networks…"):
                engine=load_engine(worker_python,store,threads)
                # Pass original bytes to the frozen inference runtime, not
                # pixels decoded by the Streamlit-side Pillow version.
                result=engine.analyse(upload.getvalue())
                st.session_state["analysis_result"]=result
                st.session_state["analysis_digest"]=digest
        except Exception as exc:
            logging.getLogger("prototype").error("Inference failed: %s",type(exc).__name__)
            st.session_state["analysis_error"]="Analysis could not be completed. Contact the prototype administrator."

with right:
    st.subheader("Screening result")
    r=st.session_state.get("analysis_result")
    if st.session_state.get("analysis_error"):
        st.error(st.session_state["analysis_error"])
    if r is None or st.session_state.get("analysis_digest")!=digest:
        with st.container(border=True):
            st.markdown("**Ready for analysis**")
            st.write("Upload a research retinal photograph and select Analyse image to see the ensemble decision, model scores and visual explanation.")
    else:
        with st.container(border=True):
            # Do not use a reassuring green medical status or diagnose.
            if r["target"]:
                st.warning("**Refer for review** · Research label",icon="⚠️")
            else:
                st.info("**Low concern** · Research label",icon="ℹ️")
            c1,c2=st.columns(2)
            with c1:
                st.metric("Ensemble glaucoma score",f'{r["ensemble_score"]:.1%}')
            with c2:
                st.metric("Selected-class score",f'{r["selected_class_score"]:.1%}',
                          help="Uncalibrated score for the selected label; not the chance that the result is correct.")
            st.caption(f'Frozen screening cutoff: {r["threshold"]:.2%} · Equal-weight mean of model scores. Neither score is a calibrated clinical probability.')
            for name in MODELS:
                score=r["scores"][name]
                st.progress(float(score),text=f"{MODEL_LABELS[name]} · {score:.1%}")
            st.caption("The screening label is not a medical diagnosis or treatment recommendation.")

        with st.container(border=True):
            st.markdown("**Visual explanation · Grad-CAM**")
            options=("ensemble",*MODELS)
            names={"ensemble":"Fused ensemble heatmap",**MODEL_LABELS}
            choice=st.selectbox("Explanation view",options,format_func=names.__getitem__,key="overlay_choice")
            target="glaucoma" if r["target"] else "normal"
            st.caption(f"Target class for all maps: {target}. Warm colors indicate greater normalized activation.")
            if r["constant_maps"][choice]:
                st.warning("No nonconstant positive Grad-CAM signal was available for this view. Showing the original resized image instead.")
                st.image(r["preview"],width="stretch")
            else:
                st.image(r["overlays"][choice],width="stretch")
            missing=[MODEL_LABELS[name] for name in MODELS if r["constant_maps"][name]]
            if missing:
                st.caption("Constant component map(s): "+", ".join(missing)+". These contribute zero activation to the equal-weight fusion.")
            st.caption("Heatmaps illustrate model sensitivity, not the location or presence of disease. Randomization testing found limitations, including blank maps.")

with st.expander("Evaluation and limitations",expanded=False):
    st.markdown("The three networks were trained on RIM-ONE DL and independently evaluated on RIM-ONE DL hospital-held-out and ACRIMA external images. They were not trained on ACRIMA.")
    st.markdown("""
| Ensemble evaluation | Accuracy | Sensitivity | AUC |
|---|---:|---:|---:|
| RIM-ONE DL (174 images) | 81.03% | 80.36% | 0.895 |
| ACRIMA (705 images) | 70.07% | 75.51% | 0.782 |

The validation target of 90% sensitivity was not met on either test dataset.
The Grad-CAM review included incorrect predictions; some maps were constant or remained similar under partial parameter randomization.
This prototype has not been clinically validated. Do not upload patient-identifiable images or use results for patient care.
""")
    st.caption("Scores and thresholds remain frozen from the completed experiment. Images are analyzed on this private server; no external inference provider is used.")
