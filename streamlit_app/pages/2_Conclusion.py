"""
pages/2_Conclusion.py
Key findings and recommendations.
"""

import streamlit as st

st.set_page_config(page_title="NEU Steel Defect | Conclusion", layout="wide")
st.title("Conclusion")

st.markdown(
    """
    ### Key findings
    - Dataset is perfectly balanced: 300 images per defect class (1800 total).
    - A 3-block CNN (trained on 64x64 grayscale images) reaches about **90% test accuracy**.
    - `inclusion` and `pitted_surface` are the hardest classes to tell apart (lowest F1 scores) —
      their surface textures are visually similar.
    - `crazing`, `patches`, `rolled-in_scale` and `scratches` are classified very reliably (F1 > 0.94).

    ### Recommendations
    - Collect more varied `inclusion` / `pitted_surface` examples, or add targeted augmentation
      (rotation, brightness jitter) for just those two classes.
    - For production use, add a "low confidence" fallback that routes uncertain predictions
      (max softmax probability below ~0.6) to manual inspection.
    - Try transfer learning from a pretrained CNN (e.g. MobileNet on grayscale-replicated channels)
      if more accuracy is needed than the from-scratch CNN provides.
    """
)
