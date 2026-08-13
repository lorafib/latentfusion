for k in {0..7} ; do
    python ./pca_analysis.py --outdir pca_3d_characters_tpose_${k} --pca-k-start ${k} \
    /path/t/test_feats3d//Objaverse_09c0a8378a2d37b17abdd385d1aeb870776ca808f41698507acf71524266e568/feats3d.pth \
    /path/t/test_feats3d/Objaverse_02981a217655a2a5241bfc131b6877772e8e39f6c312b6b6e73ee0f9367b7397/feats3d.pth \
    /path/t/test_feats3d/Objaverse_00bdae9622905ee98d5ea9bdf14b2698a3eb79f97dbfdfcd92a3172c682ce9ec/feats3d.pth \
    --sdf-files \
    /path/t/test_feats3d/Objaverse_09c0a8378a2d37b17abdd385d1aeb870776ca808f41698507acf71524266e568/pred_sdf.pth \
    /path/t/test_feats3d/Objaverse_02981a217655a2a5241bfc131b6877772e8e39f6c312b6b6e73ee0f9367b7397/pred_sdf.pth \
    /path/t/test_feats3d/Objaverse_00bdae9622905ee98d5ea9bdf14b2698a3eb79f97dbfdfcd92a3172c682ce9ec/pred_sdf.pth 
done