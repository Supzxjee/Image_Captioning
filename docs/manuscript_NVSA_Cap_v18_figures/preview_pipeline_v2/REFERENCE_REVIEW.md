# Figure style review

Viewed actual figure pages downloaded from primary sources.

- SmallCap, CVPR 2023, Figure 2, PDF page 3. CLIP vision, cross-attention, GPT-2, datastore and token stacks communicate the mechanism. The figure does not label a concrete 768 to 512 feature projection. https://openaccess.thecvf.com/content/CVPR2023/papers/Ramos_SmallCap_Lightweight_Image_Captioning_Prompted_With_Retrieval_Augmentation_CVPR_2023_paper.pdf
- ViTCAP, CVPR 2022, Figure 2, PDF page 3. Includes a Linear Projection block and feature-token graphics, without a numeric 768 to 512 label. This is patch embedding in that method and is not the same operation as our post-CLIP feature projection. https://openaccess.thecvf.com/content/CVPR2022/papers/Fang_Injecting_Semantic_Concepts_Into_End-to-End_Image_Captioning_CVPR_2022_paper.pdf
- ViPCap AFM 2024 poster viewed as a supplementary design reference only, not substituted for the official article. Uses an overview with feature grids and a separate detail panel. https://adaptive-foundation-models.org/posters/ViPCap_AFM_2024_Poster.pdf

The sample supports leaving concrete feature dimensions in implementation prose rather than the main overview. It does not establish a universal rule against dimensions in paper figures. Preview v3 removes projection dimension and decoder depth, keeping architecture unchanged. Main paper has not been changed.
