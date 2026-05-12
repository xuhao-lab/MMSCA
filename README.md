MMSCA 核心网络架构：
ABA (自适应波段注意力):动态评估并赋予不同输入波段特定的重要性权重。
HSM (混合特征变换模块):结合多尺度一维卷积（1D-CNN）与通道混洗（Channel Shuffle）机制，高效捕获局部光谱细节。
MSCAM (多尺度通道注意力模块):利用渐进式通道注意力（Progressive Channel Attention）提取全局上下文表征。
多任务预测头 (Multi-Task Heads)依托硬参数共享机制，同步输出 6 种生物碱的预测含量。
