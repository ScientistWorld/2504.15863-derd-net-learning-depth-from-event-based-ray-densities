# Paper's Method

## Key Contribution

DERD-Net learns to predict depth from local event-ray density volumes instead of taking the maximum-count depth plane independently at each pixel. The design processes each selected local Sub-DSI independently, giving fixed model complexity regardless of camera resolution.

## Approach

Event streams and known poses are accumulated into disparity space images with inverse-depth levels. Pixels with sufficient ray density are selected, and a normalized `D x 7 x 7` Sub-DSI around each selected pixel is used as one training example. DERD-Net applies a 3D convolution with kernel `(3,3,3)`, depth padding, and depth stride 2; flattens each convolved depth layer; feeds the sequence through a GRU; and regresses normalized depth with dense layers. The single-pixel version outputs one central depth; the multi-pixel version outputs a 3x3 neighborhood.

## Main Claims

The primary claim is that learned local processing of DSIs substantially reduces depth error compared with EMVS/MC-EMVS argmax extraction. A second claim is that the approach can increase depth completeness by using denser pixel selection or multi-pixel output while keeping error below prior methods. The paper also claims the compact local architecture generalizes across MVSEC splits and remains robust to imperfect poses.
