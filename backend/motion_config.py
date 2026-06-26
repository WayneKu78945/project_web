default_scope = "mmaction"

model = dict(
    type="RecognizerGCN",
    backbone=dict(
        type="STGCN",
        graph_cfg=dict(layout="coco", mode="spatial"),
        in_channels=3,
        gcn_adaptive="init",
        gcn_with_res=True,
        tcn_type="mstcn",
    ),
    cls_head=dict(type="GCNHead", num_classes=3, in_channels=256),
)

test_cfg = dict(type="TestLoop")

test_pipeline = [
    dict(type="PreNormalize2D"),
    dict(type="GenSkeFeat", dataset="coco", feats=["j"]),
    dict(type="UniformSampleFrames", clip_len=100, num_clips=1, test_mode=True),
    dict(type="PoseDecode"),
    dict(type="FormatGCNInput", num_person=1),
    dict(type="PackActionInputs"),
]
