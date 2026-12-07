# 两个可由观测量核验的局部命题

记 \(h\) 为代码使用的局部实测点距，\(\tau\) 为无扰动流形的到达半径下界，\(r_{\rm probe}\) 为构造端点球壳的局部物理半径，\(\epsilon_{\rm occ}\) 为占据查询容差。当前直弦实现测试 \(r_{\rm probe}\in\{4.25h,6.25h,8.25h\}\)，采用 \(\epsilon_{\rm occ}=0.94h\)。到达半径与探测半径的角色分别是几何正则性和观测尺度。

## 命题一　实测锚点弦的切向误差

设 \(M\subset\mathbb R^3\) 是具有至少 \(\tau>0\) 到达半径的嵌入流形，\(p,q\in M\) 属于同一光滑结构。令 \(P_T,P_N\) 分别表示 \(T_pM\) 与其正交补上的投影。实测锚点满足 \(\tilde p=p+e_p,\tilde q=q+e_q\)，其中 \(\max(\|e_p\|,\|e_q\|)\le\eta\)。定义 \(\ell=\|\tilde q-\tilde p\|>0\) 与 \(v=(\tilde q-\tilde p)/\ell\)。则

\[
\sin\angle(v,T_pM)=\|P_Nv\|
\le
\min\left(1,\frac{(\ell+2\eta)^2}{2\tau\ell}+\frac{2\eta}{\ell}\right).
\]

如果验证出 \(a h\le \ell\le b h\)，其中 \(0<a\le b\) 固定，并且 \(\eta=O(h)\)，上界为 \(O(h/\tau+\eta/h)\)。无扰动时化为 \(\ell/(2\tau)\)。固定噪声幅度而不断缩短弦长会放大扰动项，因而步距下降本身无法保证方向更准确。

**证明。** Federer 的到达半径不等式给出 \(\|P_N(q-p)\|\le\|q-p\|^2/(2\tau)\)。又有 \(\|q-p\|\le\ell+2\eta\)，并且 \(\|P_N(e_q-e_p)\|\le 2\eta\)。对观测弦的法向投影使用三角不等式并除以 \(\ell\) 即得。对半径 \(\tau\) 的圆，无扰动不等式取等。 [Federer, Curvature Measures, Theorem 4.18](https://doi.org/10.1090/S0002-9947-1959-0110078-1) · [Aamari, Theorem V.4，明确列出切空间形式](https://www.math.ens.psl.eu/~eaamari/files/Aamari_PhD_thesis.pdf#page=90)

**多方向推论。** 取 \(m\) 条共用同一参考切空间的实际锚点弦，构成矩阵 \(V=[v_1,\ldots,v_m]\)。记各弦上式右侧为 \(\beta_i\)，令 \(\widehat T\) 为 \(V\) 的前 \(d\) 个左奇异向量张成的子空间，\(d=\dim T_pM\)。当 \(\sigma_d(V)>0\) 时，

\[
\sin\theta_{\max}(\widehat T,T_pM)
\le
\min\left(1,\frac{\sqrt{\sum_i\beta_i^2}}{\sigma_d(V)}\right).
\]

设 \(U_d,\Sigma_d,Z_d\) 为对应的截断奇异分解，则 \(P_NU_d=P_NVZ_d\Sigma_d^{-1}\)。取谱范数并用 \(\|P_NV\|_2\le\|P_NV\|_F\) 即得。如果实测传播只沿面内一条方向，\(\sigma_2(V)\) 可以很小，面切空间便缺少双向激励。命题适用于同一光滑片上的锚点。交点选错分支、任意累计惯性速度以及跨越多个切空间后的全程方向需要额外假设。

## 命题二　有限方向内球查询的局部体支撑与薄片分离

取以 \(p\) 为种子的非退化探测四面体 \(S=\operatorname{conv}\{p,q_1,q_2,q_3\}\)，\(q_i\) 在半径 \(r_{\rm probe}\) 的球壳上。记 \(c,\rho\) 为内心与内切半径，\(\lambda=0.96\rho\) 为实现中的内球查询半径。取方向集 \(D=\{u_i\}\subset\mathbb S^2\)，覆盖半角为 \(\delta\)，即每个球面方向与某个 \(u_i\) 的夹角至多为 \(\delta\)。每个内球查询 \(y_i=c+\lambda u_i\) 均命中一点 \(x_i\)，满足 \(\|x_i-y_i\|\le\epsilon_{\rm occ}\)。

**凸填充证据。** 若 \(\lambda\cos\delta>\epsilon_{\rm occ}\)，见证点凸包含有以 \(c\) 为中心、半径 \(\lambda\cos\delta-\epsilon_{\rm occ}\) 的球。进一步，若所有见证来自同一闭凸局部物体 \(K\) 的 \(\eta\) 邻域，则当

\[
R_{\rm cert}=\lambda\cos\delta-\epsilon_{\rm occ}-\eta>0
\]

时，\(B(c,R_{\rm cert})\subset K\)。

**证明。** 对任意单位方向 \(w\)，取 \(w^\mathsf{T}u_i\ge\cos\delta\)。见证点凸包的支撑函数至少为

\[
w^\mathsf{T}x_i\ge w^\mathsf{T}c+\lambda\cos\delta-\epsilon_{\rm occ}.
\]

按全部方向的支撑函数比较即可得第一个包含式。若 \(\operatorname{dist}(x_i,K)\le\eta\)，则 \(h_K(w)\ge w^\mathsf{T}x_i-\eta\)。再次比较支撑函数得第二个包含式。

**正交薄片分离。** 设局部所有可能命中点只来自 \(m\le 3\) 张正交平板的厚度带
\(\bigcup_{j=1}^m\{|n_j^\mathsf{T}x-b_j|\le\sigma\}\)。假设内球全部可能命中点所在的 \(B(c,\lambda+\epsilon_{\rm occ})\) 也满足这项来源约束。定义

\[
\gamma_m(\delta)=\frac{\cos\delta}{\sqrt m}
                           -\sqrt{1-\frac{1}{m}}\sin\delta.
\]

若 \(\lambda\gamma_m(\delta)>\sigma+\epsilon_{\rm occ}\)，则至少一个内球查询落在所有膨胀厚度带之外，有限内球检验必拒绝。

**证明。** 对每张平板取 \(s_j=\operatorname{sign}(n_j^\mathsf{T}c-b_j)\)，零点可任取符号。单位方向 \(w=\sum_j s_j n_j/\sqrt m\) 同时朝远离各平板的方向。设 \(u_i\) 是覆盖 \(w\) 的模板方向。其沿 \(s_j n_j\) 的分量至少为 \(\gamma_m(\delta)\)，由 \(u_i\) 在 \(w\) 的正交分解和柯西不等式得到。因此 \(|n_j^\mathsf{T}y_i-b_j|\ge |n_j^\mathsf{T}c-b_j|+\lambda\gamma_m(\delta)>\sigma+\epsilon_{\rm occ}\)，查询无可能命中。

**与实现阈值的关系。** 用凸包支撑面计算当前 28 方向模板得到 \(\cos\delta\approx0.869553\)、\(\delta\approx29.5933^\circ\)。因此，即使 \(\eta=0\)，上式的凸包保守正半径也需要 \(\rho/\epsilon_{\rm occ}>1.19794\)，而实现的初筛为 \(1.18\)。对于三张正交平板，\(\gamma_3\approx0.09882\)，该分离界是保守充分条件。实际旋转压力测试的通过率是经验结果。

若 \(\Delta=|\det((q_1-p)/r_{\rm probe},(q_2-p)/r_{\rm probe},(q_3-p)/r_{\rm probe})|\)，可由 \(\rho=3\,\mathrm{Vol}(S)/\mathrm{Area}(\partial S)\) 与面积上界得到 \(\rho\ge \Delta r_{\rm probe}/7\)。实践使用测得的 \(\rho\)，保留这个下界便于将条件换算为探测半径。对正交等长四面体可直接算得 \(\rho=r_{\rm probe}/(3+\sqrt3)\)。

**候选通过所需的采样条件。** 若一个给定四面体候选满足方向及行列式阈值，端点、边弦、体侧样本、额外的中心径向样本、内球样本都落在体内，并且这些位置的填充距离加观测扰动幅度至多为 \(\epsilon_{\rm occ}\)，则相应查询均通过。额外径向终点可以落在四面体之外，因此需要单独的局部沿径向覆盖条件。

**适用范围。** 凸包内球首先是有限见证的凸支撑结论。有限查询无法排除位于查询之间的空洞，壳层也能围出三维凸包。恢复真实体内球需要同体、局部凸支撑和误差上界。非凸凹口使某些内部可达路径的直段离开实体。2.5D 扫描通常缺少足够的体内填充观测。这些情形不具有保证候选通过的前提。
