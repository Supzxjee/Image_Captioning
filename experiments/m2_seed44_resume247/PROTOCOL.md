# Tiếp tục M2 CE44 từ v247

User duyệt tiếp tục từducanh3/notebook7bc83c4c76/247. Latest checkpointSHA135475203549d41e0c076a870a9b052a3fde387a2a1b5c3c20c58064633b2802 tại164500updates/epoch10/batch5101. Chạy12610updates còn lại đến177110, giữ optimizer/RNG/cursor/scheduler/identity/trainingpayload như cũ. Besttạm7SHAb1da53a5…, khôngbắtbuộc bestcuối7. ChọnmaxVALIDCIDEr sau10epoch. Cap6h làgiới hạnmã,khôngETA.

Logv247 có3dòngsau checkpoint. Prefix của training.jsonl với updates<=164500 cóSHA7719127f… đúngreceipt. Giữ bảnfull trongOutput; tạo overlay riêng, weightsymlink tớifile đãSHAverify, metadata copy. Chỉdùngprefix saukhiSHAkhớpchínhxác, khôngsửanguồnOutput/userinput. Khôngđổipayloadtrain đểtránhmismatchidentity. Guardseed/method/source/checkpoint/cursor giữnguyên. APIexact247 hoặcwholemountedOutput.

NotebookchỉhoànthànhCE10+VALID, chưaTEST/RR. UsertựchạyT4x2/Internet/3Dataset nhưseed44 vàSecretcodex cóquyềnđọcv247. Agentstatic/mockmetadata,khôngTorch/checkpointload/GPU.
