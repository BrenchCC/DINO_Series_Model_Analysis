DINO系列是Meta AI主导发布的通用视觉基础模型，作为视觉自监督范式（SSL）的关键突破，DINO 系列以 "去噪自蒸馏" 为核心脉络：DINOv1 首创该机制，通过师生网络对比学习实现无标注表征提取，在 ImageNet K-NN 分类中超越 BYOL 等框架；DINOv2 进一步优化Vision Transformer（ViT）适配性，强化通用表征的跨任务迁移能力；DINOv3 则通过 17 亿图像规模化训练，首次实现冻结骨干网络在密集预测任务上超越系统性方案，完成从基础表征到实用任务落地的关键跨越。该系列通过持续迭代，逐步解决自监督模型性能、泛化性与工业化落地的核心痛点，不仅重构了视觉无监督学习的技术路径，更为通用视觉智能的发展提供了清晰的演进范式。
DINOv1：自蒸馏的开创性探索
  - Paper: https://arxiv.org/abs/2104.14294
  - 关键信息
  通过Self-supervised learning(SSL)的方式，设计Student&Teacher model，两者structure一致而parameters不一致。通过student model来学习teacher输出feature的分布来完成student & teacher的参数优化。loss function为cross-entropy loss H(T, S)；推理过程中使用teacher checkpoint来加载模型
    - Model Student & Pseudo code
    
![alt text](images/1.PNG) ![alt text](images/2.PNG)
    - Image View & crops的选择
    构造2个global crops：分辨率为224 x 224 crops，以及若干个local crops：分辨率为96 x 96 crops；所有的 image crops都会输入给student model，只有global crops会输入给teacher model。loss function 会考虑所有image pair，具体公式如下：
![alt text](images/3.PNG)
    - Model  Architecture & 训练策略
      - 训练阶段Student & teacher model均采用ViT + projection head，推理阶段只保留ViT作为feature extractor；project head采用“3层MLP + 1层FC”，参考其他ViT的设置，模型未添加任何Batch Normalization层（BN-free）
      - Student model 采用stochastic gradient descent （SGD）更新参数
      - Teacher model采用exponential moving average (EMA) 的方式更新，更新策略为 $$θt ←λθt + (1−λ)θs$$
  - Takeaway：
  Q：为什么teacher model用EMA，而非gradient descent来更新参数？
  A：因为 teacher 是 student 的“目标分布”，需要稳定、平滑、不参与梯度更新。EMA 能让 teacher 成为 student 的长期平均，提供稳定信号，防止 collapse，并提高训练稳定性和泛化能力。若 teacher 用gradient descent，会和 student 同步震荡，目标变得不稳定，训练直接崩掉。
  Q：在这里的蒸馏学习中，为什么使用H(T, S)，而非直觉上的KL(T||S）
  A：因为从公式上来看： $$KL(T|S) = \sum P_tlog(P_t/P_s) = H(T,S) - H(T)$$ 由于只有Student的参数参与到SGD计算中，因此loss中 $$H(T)$$ 部分不对参数更新有任何影响。二者在模型学习中是等价的。同时cross entropy计算更加简单，降低计算复杂度
  Q：训练中如何防止学习坍塌（Collapse）
      A：Teacher model 输出通过中心化（centering） 和 锐化（sharpening） 操作：
      - 中心化​： $$z_t - mean(z_t) \to z_t$$ ，防止输出偏向某一均值导致多样性丧失。
      - 锐化​：降低温度参数 τt（如0.04），使输出分布更尖锐，增强特征判别性。
  Q：推理阶段为什么使用teacher checkpoint去加载模型，而非student checkpoint？
![alt text](images/4.PNG)
DINOv2：通用视觉表征的强化
  - Paper:
    - DINOv2: https://arxiv.org/abs/2304.07193
    - DINOv2 needs register: https://arxiv.org/pdf/2309.16588
    - DINOv2 meets text: https://arxiv.org/abs/2412.16334
  - 关键信息
    - loss改进：在dino loss的基础上增加了patch-level loss和KoLeo regularizer loss，前者为了捕捉更细粒度的特征（通过mask student patch tokens，通过ibot head输出feature vector，并计算其与对应位置未mask的teacher patch token cross entropy loss）；后者为了增加正则项提高训练稳定性
    $$L_{dinov2} = L_{dino} + L_{ibot} + L_{Koleo} = -\sum p_t log(p_s) - \sum p_{ti} log(p_{si}) - \frac{1}{n}\sum log(d_{n, i})$$
      - 关于KoLeo Regularizer的意义，细节如下：
        $$d_{n, i} = min_{j \neq i}||x_i, x_j||$$，该loss可以改善特征坍塌的问题：增大特征空间的“熵”，避免特征聚成一团，从而显著提升特征的辨别性和覆盖度。
    - Efficient training methods：sequence-packing, flash-attention, fsdp, efficient stochastic depth
    - 模型蒸馏：利用ViT-g来蒸馏 ViT-b和ViT-l，用一个 frozen large teacher 作为目标，student 用梯度下降训练，同时维护一个 EMA 的 student 副本（spare EMA）作为最终/评估模型；训练时对 loss/训练循环做了若干修改：
      - 去掉了Masking策略（即patch-level loss）
      - 去掉efficient stochastic depth策略
      - Teacher & student均输入两张global  crops，不再使用local crops进行loss计算和参数更新
    - 显式增加register token，"to avoid high-norm tokens appearing during inference primarily in low-informative background areas of images"，这里的热力图是通过计算每一个patch token的l2-norm来得出的值。outlier出现现象：大尺寸模型，1/3训练之后，在layer15后展现出差异性。outlier出现的假设：“large, sufficiently trained models learn to recognize redundant tokens, and to use them as places to store, process and retrieve global information. ”
      
[text](dino.md) ![text](images/5.png) ![text](images/6.png) ![text](images/7.png)
    - 一个值得关注的细节：为什么DINOV2把[CLS] token放在image token末尾，而非常规ViT将其放在开头呢？
    一个合理的解释：如果放在开头，在训练初期 [CLS]对attention的分布影响过大，从而干扰了patch-to-patch的自对齐和表示学习，而patch-level loss实际是DINOV2提出的关键点之一，其对语义分布，下游dense task的表征能力至关重要。DINOv2 把 CLS 放在序列最后，是为了减少 CLS 对训练初期注意力分布的干扰，让 patch tokens 能更稳定地学习空间结构与语义一致性。CLS 在结尾能更自然地充当信息汇聚，而不会主导 attention。
    - 对齐图文模态 ，提出dino.txt 作为CLIP的替代方案，展现出在图文匹配，语义分割上的优秀能力
      - 同时利用[CLS]token & pooling(patch token）作为image embeddings, 旨在结合global and local information
      - visual增加 2层 transformer block，用来对齐不同模态信息
      - 训练数据构造方法，保证训练数据的平衡性，提升训练效果
![alt text](images/8.png)
DINOv3：SSL集大成者
  - Paper https://arxiv.org/abs/2508.10104
  - 关键信息
    - 模型尺寸scaling：单纯的增大模型尺寸和训练数据量会带来问题：1）训练的不稳定；2）global task（如分类等任务）效果提升但是dense prediction（目标检测，语义分割等任务）效果下降；改善的手段：
      - 沿用了DINOv2的训练loss，包含L_dino, L_ibot, L_koleo
      - 在backbone后针对global crop和local crop都增加了LN层
      - Position Embedding使用了2D-RoPE，同时增加了扰动：
We also employ a custom variant of RoPE: our base implementation assigns coordinates in a normalized [−1,1] box to each patch, then applies a bias in the multi-head attention operation depending on the relative position of two patches. In order to improve the robustness of the model to resolutions, scales and aspect ratios, we employ RoPE-box jittering. The coordinate box [−1, 1] is randomly scaled to [−s, s], where s ∈ [0.5, 2]. Together, these changes enable DINOv3 to better learn detailed and robust visual features, improving its performance and scalability. 
        - 关于2D-RoPE：
[text](dino.md) ![text](images/9.png) ![text](images/10.png) ![text](images/11.png)
    - 预训练策略
      - 在完成linear warm-up后，采用constant lr, weight-decay, teacher ema momentum
      - Gram-anchoring: 延长训练时间会带来patch-level representation的不一致性，引入gram anchoring objective来解决这个问题
        设置Gram Teacher（以更慢的速度更新的Teacher model，every 10k iteration）作为Gram Anchor，通过计算Student Gram Matrix和Teacher Gram Matrix的L2 Norm来产生L_gram（只在global crop上计算 L_norm），在训练的后期(1M iteration）将该loss引入objective function. Gram Matrix计算的是patch embedding两两之间的cosine similarity；加入Gram anchoring后iBot loss又可以持续下降，但是对dino loss的影响几乎没有。
![alt text](images/12.png) ![alt text](images/13.png)
        - 效果比对：
![alt text](images/14.png)
      - Higher Resolution Features: 对输入Gram teacher的image用2x的尺寸输入，而后在计算matrix时用bicubic interpolation的方式做对齐；由于使用了RoPE，这样的尺寸伸缩无需做任何的框架适配；实验发现在选择Gram teacher时，选择100k/200k iteration的teacher model效果差不多，但是选择1m后的效果会裂化，这是因为太晚的时候 teacher model patch-level representation已经变差了。
    - 后训练策略
      - Multi-resolution input兼容：为适应inference时image resolution中高分辨率&多样性的特点，不同于DINOv2训练阶段一致保持固定的global/local crop size，DINOv3通过两阶段训练方案，来适配推理过程中image resolution多样的情况。训练过程中同样需要搭配Gram-anchoring使用。
        - step1: global_crop_size=256, local_crop_size=112, patch_size=16，完成一阶段训练
        - step2: global_crop_size={512, 768}, local_crop_size={112, 168, 224, 336}，完成二阶段训练；该方式训练后的模型，可以在推理阶段扩展到4K resolution.
        - 效果变化：
![alt text](images/15.png)
      - 模型蒸馏：
        - DINOv3直接利用fixed 7B model作为teacher，训练目标（loss设置）和第一阶段训练任务保持一致，通过gradient decent的方法来更新student model，同时维护一个EMA版本作为最终蒸馏版本。
        - 蒸馏策略的调整，实现高效多个尺寸的student model 并行蒸馏。
      - Text alignment：利用 pretrained visual backbone 来进行更有效的image-text alignment，沿用LiT 训练范式，具体细节及训练提升点如下：
        - 训练text encoder时 冻结 visual backbone，同时在visual 侧增加两层（可训练）transformer layer来增加训练灵活性
        - 对比学习时，visual embedding 同时拼接了【CLS】位置 embedding和 mean-pooled image token embeddings，从而实现global & local visual features的结合。
    - 效果（下游应用场景）
      展示dense/global image representation强大的效果；同时叠加简单的策略/模块，DINOv3便可以在复杂场景下（如object detection, semantic segmentation, 3D view estimation, or relative monocular depth estimation，etc. )
      - Dense feature performance：
        - Qualitative Analysis：更锐利、噪声少，同时有更强的语义连贯性。关于基于PCA来做特征图生成时的歧义 “Because of the sign ambiguity in PCA (eight variants) and the arbitrary mapping between principal components and colors (six variants)”，主要源自于1）principle component的方向性会导致亮暗或者色相颠倒，这里2^3 = 8；2）principle compement到RGB的三通道的影视，会存在6种排列。实际使用时全部尝试并选择效果最好的case。
![alt text](images/16.png)
        - Dense Linear Probing：（选择semantic segmentation，monocular depth estimation场景），均优于SAM变体，弱监督模型，以及其他自监督模型。这里解释下Dino用于这两个下游任务的方法：
          - 结构：Backbone + Linear layer (+ BN) → classifier logits
          - Freeze Backbone，训练linear layer & BN
        - 其他task：3D Correspondence Estimation, Unsupervised Object Discovery, Video Segmentation Tracking, Video Classification etc，DINOv3效果均优于其他弱监督、自监督模型。
      - Robust Global image descriptors
        在Image Classification任务上，DINOv3搭配trained linear classifier，使得SSL模型首次达到了可以与（weakly）supervised model媲美的能力
      - Strong Foundation of Complex Computer Vision System
        不同于在 Dense feature performance 章节中展示的在简单的评测方案下，DINOv3+简单训练的线性层后的效果，本章展现了DINOv3作为backbone可以在CV系统中充当高质量的feature extractor，具体的系统设定如下：
        - Object Detection: frozen DINOv3 backbone + trained Plain-DETR
        - Semantic Segmentation: frozen DINOv3 + trained ViT Adapter & Mask2Former
        - Monocular Depth Estimation: 沿用 Depth Anything V2方案，将DINOv2 换为 DINOv3
        - 3D understanding：沿用Visual Geometry Grounded Transformer(VGGT)方案，将DINOv2 backbone 换为 DINOv3

