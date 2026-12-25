# Tiếp tục seed44 từ v247

Import M2_CE_SEED44_RESUME_V247_API_2GPU.ipynb trongDownloads. GPU T4x2, InternetON. Gắn3Dataset ducanh2403/visual-cache, vuthetam/mscoco-2014, ducanh2403/csa-semantic-banks-v130. Bật Secretcodex/KAGGLE_API_TOKEN cóquyềnđọcducanh3/notebook7bc83c4c76/247. SOURCE_VERSIONđãđiền sẵn. RESUME_ROOTđểtrống dùngAPI; hoặcmounttoànbộOutputv247rồiđiềnroot.

Nạp latestcheckpoint SHA13547520…tại164500updates/epoch10batch5101, giữoptimizer/scheduler/RNG/cursor, chạyđến177110vàchấmVALID10. BesttheomaxVALIDtrêntoànbộ10epoch, best7hiệntạikhôngbịghiđètrừkhiVALID10tốthơn. KhôngTEST/reranktronglượt này.

Log3dòngsaucheckpointđượcgiữbảnsao trongresume_log_audit. Mãchỉsửdụngprefix nếuSHAkhớpreceipt7719127f…; overlayriêng, khôngsửaOutputv247 gốc, khôngđổitrainingpayload. CheckpointSHAkiểmtratrước khi nạpmodel.

WALL_HOURS6 làcap gồmsetup/traincònlại/VALIDmetrics,khôngETA. GiữtoànbộOutput vàgửi m2_only_bank_alignment_seed44_resume247_review.zip kèmsốSaveVersionmới. Đãstatic/mockmetadata + real-logprefix audit,chưaTorch/GPU/model/downloadweights trênhost.
