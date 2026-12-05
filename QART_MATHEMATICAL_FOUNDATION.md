# QART — cơ sở toán học cho replay trajectory RL dưới quantization

Ngày 2026-12-05, Asia/Bangkok. **Phân tích CPU/tài liệu; không chạy GPU, không đổi loss hay checkpoint.**

## 1. Mệnh đề nghiên cứu chính

Ta muốn **tái sử dụng trải nghiệm đã sinh trong quá trình RL BF16 để học một policy triển khai low-bit**, thay vì chỉ làm tròn final checkpoint hoặc phải sinh lại toàn bộ dữ liệu bằng policy low-bit. Trong pilot, cách thực hiện là SFT trên các rollout được verifier cũ chấm đúng, với forward QDQ và backward STE. Thứ tự thời gian được giữ, nhưng curriculum không phải điều kiện để định nghĩa ý tưởng chính.

Phần toán dưới đây xác lập ba điều:

1. Replay-SFT khớp một **phân phối hành động được chấp nhận trong lịch sử**, có thể được tối ưu trực tiếp qua forward quantized. Nó không tự khớp final teacher hay tái hiện gradient GRPO.
2. Loss dưới quantization chứa cả chất lượng policy BF16 lẫn tương tác giữa policy và sai số quant. Vì vậy, tối ưu qua forward quantized có lý do về mặt mục tiêu, nhưng **điểm native tốt hơn chưa chứng minh sai số quant nhỏ hơn**.
3. Thêm KL với final teacher tạo một mục tiêu pha trộn. Có thể chứng minh nghiệm lý tưởng của mục tiêu đó; không thể suy ra KL heldout hoặc accuracy luôn cải thiện sau 50 bước STE/Adam.

Đây là các đồng nhất thức và bound có điều kiện, **không phải định lý QART luôn thắng QAT/QAD**. Các công cụ toán là chuẩn; điểm nghiên cứu cần đánh giá là cách tái sử dụng lịch sử RL và hiệu quả thực nghiệm.

## 2. Ký hiệu và đối tượng thực sự đã train

| Ký hiệu | Nghĩa |
|---|---|
| \(\theta_0,\theta_T\) | Checkpoint trước RL và final BF16 RL; pilot \(T=50\) |
| \(B_k\) | Behavior policy tại lần sinh rollout thứ \(k\) của RL BF16 |
| \(\mathcal H_k^+\) | Rollout ở batch nguồn \(k\) có **reward cũ bằng 1** |
| \(h_{i\ell}=(x_i,y_{i,<\ell})\) | Prefix teacher-forced, gồm prompt và token đã quan sát |
| \(m_{i\ell}\) | Completion-loss mask; prompt không nằm trong loss |
| \(P_\phi\) | Policy BF16 với shadow weights \(\phi\), QDQ tắt |
| \(Q_{\phi,c}^{D}\) | Policy forward QDQ, quantization state \(c\) |
| \(Q_{\phi,c}^{N}\) | Policy native sau export, do vLLM/kernels thực thi |
| \(P_T=P_{\theta_T}\) | Teacher final RL BF16, cố định khi thêm KL |
| \(v_{\log},R_\star\) | Verifier dùng lọc log và correctness thực sự muốn đánh giá; không mặc nhiên giống nhau |

\(c\) gồm recipe, numeric scales/amax, exclusions, block/layout và quy tắc dynamic scaling. Giữ nguyên recipe và calibration data **không đồng nghĩa** giữ nguyên numeric state. Trong pilot, buffers calibration toàn cục đóng băng; dynamic block scaling của vendor vẫn hoạt động.

Code đã thực hiện: Qwen2.5-Math-1.5B, source RL 50 bước/G=8, 3.200 rollout; replay giữ 1.845 record trên 377 prompt, 868.424 completion tokens, 50 source batches, không shuffle/packing. Có 208 record từ group all-correct. Behavior logprob được lưu nhưng **không được dùng trong loss replay hiện tại**.

NVFP4 training dùng ModelOpt 0.48, BF16 shadow weights/forward GEMM sau QDQ, FP32 master Adam và vendor STE; không phải native FP4 training hay cập nhật trực tiếp packed FP4 weights. Native eval dùng vLLM 0.33/CUTLASS NVFP4 trên B200. Điều đó chưa xác lập kết quả cho Hopper hoặc format/kernel khác.

## 3. Objective đúng với normalization của code

Với \(K=50\) batch không rỗng, đặt

\[
N_k=\sum_{i\in\mathcal H_k^+}\sum_\ell m_{i\ell},\qquad
L_k^D(\phi)=-\frac{1}{N_k}\sum_{i\in\mathcal H_k^+}\sum_\ell
m_{i\ell}\log Q_{\phi,c}^D(y_{i\ell}\mid h_{i\ell}). \tag{1}
\]

Mỗi source batch đóng góp một optimizer update. Trong \(L_k\), tất cả microbatch dùng **cùng mẫu số \(N_k\)**. Đây là completion-only token normalization, không phải chia riêng mỗi response rồi lấy trung bình.

Để phân tích ở **một \(\phi\) cố định**, định nghĩa functional

\[
F_D(\phi)=\frac1K\sum_kL_k^D(\phi),\qquad
w_{ki\ell}=\frac{m_{i\ell}}{K N_k},\qquad \sum_{ki\ell}w_{ki\ell}=1. \tag{2}
\]

Nếu \(N_k\) khác nhau, (2) khác loss gộp toàn bộ token với mẫu số \(\sum_kN_k\). Các NLL/KL token-weighted trong báo cáo cũng phải được phân biệt với (2). Training thực tế là **ordered incremental Adam/STE, LR warmup, gradient clipping, policy thay đổi sau từng batch**; không khẳng định đây là unbiased SGD của (2), đã tìm global minimum, hoặc đã hội tụ.

### Mệnh đề 1 — Replay-SFT là phép khớp phân phối lịch sử

Gộp các trọng số \(w\) theo prefix/action thành phân phối thực nghiệm \(\rho_{\mathcal H}(h,a)\). Đặt \(d_{\mathcal H}(h)=\sum_a\rho_{\mathcal H}(h,a)\), và \(\nu_{\mathcal H}(a\mid h)=\rho_{\mathcal H}(h,a)/d_{\mathcal H}(h)\) tại prefix có mass dương. Khi xác suất target của student dương:

\[
\boxed{F_D(\phi)=\mathbb E_{h\sim d_{\mathcal H}}\!\left[
H(\nu_{\mathcal H}(\cdot\mid h))+
D_{KL}(\nu_{\mathcal H}(\cdot\mid h)\|Q^D_{\phi,c}(\cdot\mid h))\right].} \tag{3}
\]

**Chứng minh.** Viết \(-\sum_a\nu(a)\log q(a)=-\sum_a\nu(a)\log\nu(a)+\sum_a\nu(a)\log[\nu(a)/q(a)]\), rồi lấy kỳ vọng theo \(d_{\mathcal H}\). Không cần các rollout độc lập, cũng không cần behavior policies đứng yên: đây là đồng nhất thức trên log đã cố định. □

**Ý nghĩa.** Hard-target SFT truyền thông tin qua những token thực sự đã được chọn, không cần teacher forward mới. Nó không truyền toàn bộ phân phối logit hay negative examples. \(\nu_{\mathcal H}\) khác \(P_T\), nhất là khi lịch sử chứa nhiều giai đoạn năng lực khác nhau. Log được sinh thích nghi trong RL không tự đáp ứng các giả định i.i.d. để suy ra generalization từ (3).

**Nối với sequence likelihood khi đủ điều kiện.** Nếu masks đều bằng 1 và mỗi record là quan sát đầy đủ theo **cùng** quy tắc dừng/horizon (EOS thật hoặc cắt ở đúng horizon đã định nghĩa), đặt \(a_i=1/(K N_{k(i)})\), \(s=\sum_i a_i\), và phân phối thực nghiệm trên record \(\omega_i=a_i/s\). Khi đó

\[
F_D=s\,\mathbb E_{(x,y)\sim\omega}[-\log Q^D(y\mid x)]
=s\,\mathbb E_{x\sim\omega_X}[H(\omega(\cdot\mid x))+
D_{KL}(\omega(\cdot\mid x)\|Q^D(\cdot\mid x))]. \tag{3b}
\]

Proof: khai triển autoregressive likelihood thành tổng logprob token rồi nhóm các record trùng nhau. \(s\) là hằng số theo dữ liệu, không phải tự động \(1/H\). Nếu record chỉ là prefix bị censor dưới **một horizon dài hơn**, product logprob là likelihood của cylinder event, không phải xác suất của một chuỗi đã kết thúc; không được dùng (3b) như KL của chuỗi hoàn chỉnh ở horizon đó. Do vậy không tự thay mean token KL/NLL trong log vào các sequence bounds dưới đây.

## 4. Vì sao lời giải được chấp nhận có thể mang tín hiệu học?

Đây là kết quả **lý tưởng hóa**, để giải thích cơ chế lọc thành công; không gán nguyên xi cho dữ liệu thực nghiệm.

### Mệnh đề 2 — Phân phối positive và xác suất thành công

**Giả định:** cố định prompt \(x\), chung tokenizer/decoder/horizon hữu hạn \(H\), EOS là trạng thái hấp thụ; \(B\) là một phân phối logging được chỉ định trên các chuỗi đầy đủ. Cho \(A=\{y:v(x,y)=1\}\), \(Z=B(A)>0\), và

\[
\nu^+(y\mid x)=\frac{B(y\mid x)\mathbf1_A(y)}{Z}. \tag{4}
\]

\(B\) có thể là mixture các policy lịch sử với trọng số đã chỉ định. Với student \(Q\), nếu \(D=D_{KL}(\nu^+\|Q)<\infty\), thì

\[
D=D_{KL}(\nu^+\|Q(\cdot\mid A))-\log Q(A)
\quad\Longrightarrow\quad \boxed{Q(A)\ge e^{-D}.} \tag{5}
\]

**Chứng minh.** Trên \(A\), \(Q(y)=Q(A)Q(y\mid A)\). Thế vào định nghĩa KL, dùng \(\nu^+(A)=1\) và tính không âm của KL có điều kiện. □

Nếu \(v\) chưa phải correctness mong muốn, đặt
\(\xi=\Pr_{\nu^+}[R_\star=0]\), với \(R_\star\in\{0,1\}\). Bất đẳng thức total variation/Pinsker cho

\[
\boxed{\mathbb E_QR_\star\ge \max\{0,1-\xi-\sqrt{D/2}\}.} \tag{6}
\]

**Giới hạn quan trọng.** \(D\) ở đây là **KL trên toàn chuỗi**, không phải mean token KL. \(\xi\) chưa được đo cho toàn bộ replay. Verifier cũ yêu cầu box và chỉ giữ gold box cuối; CPU audit mới phát hiện mất đáp án đa giá trị. Vì vậy gọi dữ liệu là *verifier-accepted*, không bảo đảm mọi record đúng toán học. Chín positive record đã chạm cap được giữ như quan sát bị censor, không được tự thêm EOS. Bound cho correctness của chuỗi hoàn chỉnh không tự áp dụng cho prefix này hoặc sau khi kéo dài horizon từ 3.072 lên context 4k. Phân phối prompt train cũng không phải Dev/MATH500.

Ở dữ liệu thực nghiệm, (3) là kết quả chính xác cần dùng. (5)–(6) cho biết **nếu thực sự khớp được phân phối lời giải đúng đầy đủ**, cơ chế có thể chuyển thành success probability; chưa có chứng nhận định lượng đó từ pilot hiện tại.

### Bổ đề — liên hệ cục bộ với reward learning, không phải GRPO parity

Vẫn cố định một prompt, reward nhị phân không phụ thuộc parameter, và \(B=P_\theta\). Giữ \(\nu^+\) trong (4) cố định khi lấy gradient. Với \(J(\theta)=\mathbb E_{P_\theta}v\), dưới điều kiện đổi thứ tự đạo hàm/tổng:

\[
\left.\nabla_\phi\operatorname{CE}(\nu^+,P_\phi)\right|_{\phi=\theta}
=-\frac{1}{J(\theta)}\nabla_\theta J(\theta). \tag{7}
\]

**Chứng minh.** Vế trái bằng \(-J^{-1}\sum_yP_\theta(y)v(y)\nabla\log P_\theta(y)=-J^{-1}\sum_yv(y)\nabla P_\theta(y)\). □

Đây chỉ là hướng gradient **tại đúng logging policy**, dùng sequence-weighting lý tưởng và một prompt. Trộn prompt sẽ có hệ số \(1/J(x)\) khác nhau. Actual replay dùng lịch sử/off-policy, batch-token normalization, quantized student, STE, không có group advantages/importance ratios; 208 mẫu all-correct còn có thể tạo SFT gradient dù native GRPO group đó bằng 0. Vì thế (7) không chứng minh ta đi lại đường GRPO.

## 5. Forward quantized tối ưu điều gì khác PTQ?

### Mệnh đề 3 — phân rã chính xác loss BF16 và tác động quant

Tại cùng prefix và shadow weights, gọi logits BF16 là \(z\), logits QDQ là \(z+e\), \(p=\operatorname{softmax}(z)\), \(q=\operatorname{softmax}(z+e)\), và target distribution là \(\nu\). Khi logits hữu hạn:

\[
\boxed{\operatorname{CE}(\nu,q)-\operatorname{CE}(\nu,p)
=(p-\nu)^\top e+D_{KL}(p\|q).} \tag{8}
\]

**Chứng minh.** Đặt \(A(z)=\log\sum_a e^{z_a}\). Hiệu CE bằng \(A(z+e)-A(z)-\nu^\top e\); KL bằng \(A(z+e)-A(z)-p^\top e\). Trừ hai biểu thức. □

Lấy kỳ vọng theo (2), với \(\nu=\nu_{\mathcal H}\):

\[
F_D(\phi)=F_B(\phi)+I_c(\phi),\quad
I_c=\mathbb E_{d_{\mathcal H}}[(p-\nu_{\mathcal H})^\top e+D_{KL}(p\|q)]. \tag{9}
\]

**Hệ quả:**

- BF16-SFT rồi PTQ học \(F_B\) trước; quant-aware replay tiếp xúc trực tiếp với \(F_D\), gồm tương tác \(I_c\).
- \(I_c\) có phần có dấu và phần KL không âm. Quant có thể làm CE tăng hoặc giảm ở từng token. QAT giảm CE không bắt buộc giảm weight-MSE, logit-MSE hoặc KL với BF16 teacher.
- Nếu **thêm giả định** sai số logit là noise có \(\mathbb E[e\mid h,\phi]=0\), kỳ vọng phần tuyến tính bằng 0. Actual NVFP4 không được xác nhận unbiased/độc lập; không tự gọi QAT là regularization phẳng hoặc tối ưu Hessian của quant error.
- (8) là identity của forward probabilities; STE là surrogate gradient qua rounding, không phải chứng minh gradient thật của objective rời rạc, descent hay hội tụ.

### Điều có thể và không thể nói về tối ưu

Nếu chung state \(c\), feasible parameter set \(\Phi\), dữ liệu và objective, thì

\[
\inf_{\phi\in\Phi}F_D(\phi)\le F_D(\phi_{\mathrm{PTQ}}). \tag{10}
\]

Đây là tính chất candidate thuộc tập tối ưu, **không phải bằng chứng 50 bước tìm được nghiệm đó**, cũng không bảo đảm strict improvement/heldout accuracy. Tính chất này áp dụng cả QAT thông thường, không riêng QART.

Ví dụ tồn tại sự bù sai số: predictor \(w_1+w_2\), target \(0.98\), teacher weights \((0.49,0.49)\). Round từng weight lên integer gần nhất cho \((0,0)\), squared loss \(0.9604\). Feasible low-bit weights \((1,0)\) cho loss \(0.0004\). Vì vậy nghiệm có ích cho task có thể khác việc làm tròn teacher. Ví dụ không khẳng định optimizer tìm được nó hoặc NVFP4 có đúng lưới integer này. Ngược lại, nếu teacher đã nằm đúng lưới và loss bằng 0 thì không phương pháp nào có thể strictly giảm loss đó.

Khởi tạo \(\theta_0\) hay \(\theta_T\) không đổi infimum khi \(\Phi,c,F_D\) giống nhau; chỉ đổi đường đi hữu hạn và optimizer state. Trong thực nghiệm, recovery calibration digest `b8238e80...fc6843` khác from-origin/KL `981c48e1...164392`: so sánh thực dụng này gồm **initialization và calibration đi kèm**, chưa cô lập riêng initialization.

## 6. SFT + KL với teacher cuối: nghiệm lý tưởng là gì?

Actual code dùng full-vocabulary **forward KL \(P_T\|Q^D\)**, temperature 1, coefficient \(\lambda=1\); teacher frozen/detach, cùng historical prefixes và mẫu số \(N_k\). Đặt

\[
F_\lambda(\phi)=\mathbb E_{d_{\mathcal H}}[
\operatorname{CE}(\nu_{\mathcal H},q)+\lambda D_{KL}(P_T\|q)]. \tag{11}
\]

### Mệnh đề 4 — mục tiêu tương đương soft target pha trộn

Cho \(\lambda\ge0\), \(m_\lambda=(\nu_{\mathcal H}+\lambda P_T)/(1+\lambda)\). Tại mỗi prefix:

\[
\operatorname{CE}(\nu_{\mathcal H},q)+\lambda D_{KL}(P_T\|q)
=(1+\lambda)\operatorname{CE}(m_\lambda,q)-\lambda H(P_T). \tag{12}
\]

**Chứng minh.** Dùng \(D_{KL}(P_T\|q)=\operatorname{CE}(P_T,q)-H(P_T)\), rồi nhóm các hệ số của \(-\log q\). □

Nếu từng prefix có thể chọn phân phối tùy ý, global optimum là \(q^*=m_\lambda\), không phải \(P_T\), trừ khi targets trùng nhau hoặc giới hạn \(\lambda\to\infty\). Với logit \(u\) của student:

\[
\nabla_u\ell=(q-\nu_{\mathcal H})+\lambda(q-P_T). \tag{13}
\]

Hai thành phần có thể khác hướng. Ví dụ teacher binary \((0.6,0.4)\), target action đầu; student đổi \((0.6,0.4)\to(0.9,0.1)\): hard-target CE giảm nhưng teacher-KL tăng từ 0 lên khoảng 0.3112 nats. Với \(\lambda=1\), optimum lý tưởng là \((0.8,0.2)\), vẫn có teacher-KL dương. Do đó việc KL tăng **có thể xảy ra dù sign/gradient đúng**; không có nghĩa mọi mức tăng đều vô hại.

Thêm nữa, bound/optimum trong (12) là trên replay prefixes. Shared neural parameters, 50 bước Adam/STE, train/heldout prefix shift và QDQ/native mismatch ngăn việc suy ra KL giảm đồng đều. Audit code hiện có không thấy sign/mask/detach/normalization bug; đó là bằng chứng implementation, không phải bảo đảm mục tiêu nghiên cứu đã đạt.

## 7. Từ teacher-forced loss sang native generation: cần giả định nào?

### Mệnh đề 5 — sai lệch QDQ/native đối với replay NLL

Trên **cùng prefix/action và trọng số** của (2), định nghĩa

\[
\delta(\phi)=\mathbb E_{\rho_{\mathcal H}}
|\log Q^D_{\phi,c}(a\mid h)-\log Q^N_{\phi,c}(a\mid h)|.
\]

Khi hai logprob hữu hạn, bất đẳng thức tam giác cho

\[
|F_D(\phi)-F_N(\phi)|\le\delta(\phi). \tag{14}
\]

Nếu QDQ-NLL của A tốt hơn B một margin \(m>\delta_A+\delta_B\), thì native-NLL cũng tốt hơn. **Không có kết luận accuracy từ NLL ranking này.** Sparse probe 8 prefix/top-20 token trước đây không đo hoặc upper-bound \(\delta\); weighted top-k logprob error không phải full KL hay total variation.

### Bound điều kiện — KL giữ được reward khi có coverage

Giả sử cùng prompt distribution \(\mu\), finite horizon \(H\) và EOS hấp thụ, decoder temperature 1; \(P\) là final teacher, \(Q\) là QDQ student. Đặt \(d_P\) là teacher prefix occupancy trung bình qua \(H\) vị trí, bao gồm \(x\) và vị trí. Nếu

\[
d_P(h)\le C d_{\mathcal H}(h),\qquad
\mathbb E_{d_{\mathcal H}}D_{KL}(P(\cdot\mid h)\|Q(\cdot\mid h))\le\epsilon,
\]

thì với terminal reward \(R\in[0,1]\):

\[
|J_\mu(P)-J_\mu(Q)|\le\min\{1,\sqrt{HC\epsilon/2}\}. \tag{15}
\]

Nếu thêm \(\mathbb E_{x\sim\mu}\operatorname{TV}(Q^D(\cdot\mid x),Q^N(\cdot\mid x))\le\Delta\) trên **chuỗi**, thì

\[
J_\mu(Q^N)\ge J_\mu(P)-\sqrt{HC\epsilon/2}-\Delta. \tag{16}
\]

**Chứng minh.** Chain rule cho joint distribution chung \(\mu\): KL sequence bằng \(\sum_{\ell=1}^H\mathbb E_{h\sim d_{P,\ell}}KL_{token}=H\mathbb E_{d_P}KL_{token}\le HC\epsilon\). Dùng Pinsker \(TV\le\sqrt{KL/2}\), và với reward trong \([0,1]\), hiệu kỳ vọng bị chặn bởi TV. Cuối cùng áp dụng tam giác qua QDQ/native. □

**Vì sao chưa được cắm số pilot vào (15):** dữ liệu replay hữu hạn không bao phủ toàn bộ prefix teacher; với prompt heldout, empirical coverage thường bằng 0 nên \(C\) có thể vô hạn. Chưa có upper bound \(C\), \(\epsilon\) trên occupancy cần thiết hay \(\Delta\). Mean KL trên 256 teacher-forced vị trí không chứng nhận sequence KL thấp ở horizon 4k/16k. Bound có thể vô dụng kể cả khi mean token KL trông nhỏ. Đây là điều kiện logic cho fidelity, không phải yêu cầu phải chạy thêm một ma trận thí nghiệm.

## 8. Thứ tự replay và “đi lại dấu chân RL”

Đổi thứ tự **các batch nguyên vẹn** không đổi functional (2). Đổi thứ tự update có thể đổi model cuối. Nếu đồng thời regroup record sang batch khác thì \(N_k\) và functional còn có thể đổi; cần tách hai chuyện.

Phản ví dụ chính xác với SGD: \(f_A(w)=\tfrac12(w-a)^2\), \(f_B(w)=\tfrac12(w-b)^2\), learning rate \(\eta\):

\[
w_{AB}-w_{BA}=\eta^2(b-a). \tag{17}
\]

Với \(a=0,b=1,\eta=1/2\), từ \(w_0=0\): AB cho 0.5, BA cho 0.25; từ \(w_0=1\): AB cho 0.75, BA cho 0.5. Optimum loss trung bình là 0.5. Cùng một thứ tự có thể tốt hoặc kém hơn tùy khởi tạo. Vì vậy chronology là lựa chọn thuật toán đã giữ, **chưa chứng minh curriculum có lợi**.

Nếu muốn một tracking bound, với SGD lý tưởng cùng bước \(\eta_k\):
\(\theta_{k+1}=\theta_k-\eta_kg_k^B(\theta_k)\),
\(\phi_{k+1}=\phi_k-\eta_kg_k^Q(\phi_k)\).
Giả sử \(g_k^B\) là \(L_k\)-Lipschitz và
\(\|g_k^Q(w)-g_k^B(w)\|\le\varepsilon_k\) trên vùng xét, thì

\[
\|\phi_{k+1}-\theta_{k+1}\|\le
(1+\eta_kL_k)\|\phi_k-\theta_k\|+\eta_k\varepsilon_k. \tag{18}
\]

Tách hiệu gradient tại \(\phi_k\) và dùng tam giác là chứng minh. Iteration cho tổng sai số có các tích \(\prod_j(1+\eta_jL_j)\), **không mặc nhiên co về 0**. Pilot SFT khác GRPO, nên \(\varepsilon_k\) gồm objective mismatch, không chỉ quant noise. Adam có optimizer state và STE có discontinuity; không áp dụng (18) như bảo đảm cho run hiện tại.

## 9. Gắn toán với kết quả đã có

Nguồn chuẩn: [AVG4_SESSION_REPORT.md](AVG4_SESSION_REPORT.md), raw report/audit tại `local_runs/qart-avg4-s42-20261205-a01/`. Cùng Dev256/MATH500, mỗi câu 4 sample, temperature 1, context 4k, full-reference/full-response Math-Verify, native vLLM0.33, CC2048. **Avg@4 là trung bình accuracy của 4 sample, không phải pass@4.** Các số cũ greedy/boxed-only không dùng trong bảng này.

| Pipeline | Dev đúng/1.024 | Dev avg@4 | MATH đúng/2.000 | MATH avg@4 |
|---|---:|---:|---:|---:|
| C0 BF16 | 602 | 58.79% | 869 | 43.45% |
| C0 → PTQ NVFP4 | 514 | 50.20% | 710 | 35.50% |
| Final RL BF16 | 645 | 62.99% | 958 | 47.90% |
| Final RL → PTQ NVFP4 | 531 | 51.86% | 765 | 38.25% |
| Matched BF16-SFT | 634 | 61.91% | 923 | 46.15% |
| Matched BF16-SFT → PTQ | 565 | 55.18% | 811 | 40.55% |
| Replay QAT, QDQ off | 651 | 63.57% | 968 | 48.40% |
| Replay QAT, native NVFP4 | 570 | 55.66% | 867 | 43.35% |
| Recovery QAT, QDQ off | 671 | 65.53% | 1.003 | 50.15% |
| Recovery QAT, native NVFP4 | 582 | 56.84% | 868 | 43.40% |
| Replay + KL, QDQ off | 667 | 65.14% | 996 | 49.80% |
| Replay + KL, native NVFP4 | 617 | 60.25% | 899 | 44.95% |

### Đẳng thức tách điểm tốt hơn khỏi giảm độ hụt quant

Cho \(A_B\) là accuracy BF16 shadow và \(A_N\) là native accuracy. Đặt \(g=A_B-A_N\). Với hai learner A/B:

\[
\boxed{A_N(A)-A_N(B)=[A_B(A)-A_B(B)]+[g(B)-g(A)].} \tag{19}
\]

Đây là identity mô tả, không phải causal attribution. Với MATH500 hiện có:

| So sánh | Native gain | BF16-shadow gain | Quant-gap giảm | CI95% cho quant-gap giảm |
|---|---:|---:|---:|---|
| Replay QAT so matched SFT→PTQ | **+2.80 pp** | +2.25 pp | +0.55 pp | −2.40 đến +3.55 pp |
| Replay+KL so replay QAT | **+1.60 pp** | +1.40 pp | +0.20 pp | −2.85 đến +3.25 pp |

Gap matched SFT = 46.15−40.55 = 5.60 pp; replay = 48.40−43.35 = 5.05 pp; replay+KL = 49.80−44.95 = 4.85 pp. **Điểm native tăng là thật trong phép đo, nhưng phần giảm gap riêng chưa phân biệt được với 0.** Không đồng nhất accuracy gap với numeric quantization error.

### Sổ mệnh đề — giả định — bằng chứng — giới hạn

| Mệnh đề | Trạng thái / bằng chứng | Giới hạn kết luận |
|---|---|---|
| Replay định nghĩa cross-entropy trên lịch sử accepted | Identity (1)–(3); code khớp mẫu số/mask | Không là replay GRPO, không khớp final teacher tự động |
| Dùng lời giải đúng có thể tạo success signal | (5)–(7), cần đúng reward/horizon/distribution | Verifier cũ chưa chuẩn hoàn toàn; finite log và prefix shift |
| Quant-aware forward có mục tiêu khác BF16 rồi PTQ | Identity (8)–(9) | Không bảo đảm optimizer thành công hoặc giảm MSE/KL |
| Native replay tốt hơn matched SFT→PTQ trong pilot | MATH +2.80 pp, paired CI95% [+0.45,+5.20] | Một source RL seed/50 bước; CI thăm dò, chưa chỉnh multiple comparisons |
| Native replay tốt hơn final RL→PTQ trong pilot | MATH +5.10 pp, CI [+2.70,+7.55] | Không cô lập ưu thế nguồn trajectory so với mọi data QAT khác |
| Khởi tạo từ đầu tốt hơn recovery | **Chưa có**: −0.05 pp, CI [−2.40,+2.35] | Numeric calibration khác nhau; cùng objective lý tưởng không có dominance |
| KL giúp native quality | MATH +1.60 pp, CI [−0.80,+3.90]; Dev +4.59 pp, CI [+1.17,+8.20] | MATH chưa rõ; không chứng minh mọi benchmark hoặc fidelity tốt hơn |
| QAT giảm riêng tác hại quant | Gap gain +0.55 pp, CI chứa 0 | Chưa tách khỏi BF16 policy tốt hơn |
| Giữ nguyên hành vi teacher | **Chưa chứng minh** | Accuracy giống/argmax giống không đủ; coverage và runtime chưa được chặn |
| Tái sử dụng log giảm nhu cầu teacher/rollout mới | Không cần thêm training rollout hoặc teacher forward cho hard-SFT | Không đồng nghĩa rẻ hơn toàn pipeline; KL thêm teacher forward; eval vẫn tốn compute |

Heldout QDQ teacher-KL cũ 0.01563492 → bản thêm KL 0.01836973 tại 256 vị trí/32 prompt; 16 prompt tốt hơn và 16 kém hơn, interval của chênh lệch chứa 0. Đây không phải train KL và không phải native sequence KL. Không dùng nó làm bằng chứng loss sai, cũng không bỏ qua để claim fidelity đã được cải thiện. Xem [KL_LOSS_GRADIENT_AUDIT.md](KL_LOSS_GRADIENT_AUDIT.md).

## 10. Phát biểu phù hợp để dùng trong báo cáo/paper

> Chúng tôi nghiên cứu việc tái sử dụng các trajectory được chấp nhận trong quá trình RL BF16 để thích nghi mô hình với quantization. Cách triển khai hiện tại dùng completion-only SFT dưới QDQ/STE, khởi tạo từ checkpoint trước RL; teacher-KL là một mở rộng tùy chọn. Objective tương đương khớp phân phối hành động accepted trong log qua forward quantized, thay vì tái tạo gradient RL. Trong pilot một seed, 50 bước trên Qwen2.5-Math-1.5B, bản native NVFP4 đạt MATH500 avg@4 43.35%, so với 40.55% của matched BF16-SFT→PTQ và 38.25% của final RL→PTQ. Kết quả hỗ trợ tính khả thi và chất lượng triển khai trong setting này; chưa xác lập ưu thế so với recovery QAT, đóng góp riêng của chronology/nguồn trajectory, hay giảm riêng sai số quantization.

Mục tiêu khoa học hẹp hiện tại: **liệu kinh nghiệm RL đã có có thể tái sử dụng để tạo policy low-bit hữu ích?** Không cần gói đồng thời curriculum, offline-GRPO, ultra-low-bit, convergence và fidelity thành một tuyên bố lớn. Không phát động thêm run từ tài liệu này.

Nếu RL BF16 là quy trình vốn phải làm, chi phí biên là log/filter + calibration + replay + export; hard-SFT không cần teacher forward mới. Nếu chạy RL chỉ để tạo dataset quant thì phải cộng toàn bộ chi phí RL. KL thêm teacher compute/memory; training vẫn giữ high-precision params/optimizer. Chưa có định lý tiết kiệm tổng chi phí hoặc bằng chứng thay thế mọi QAT/QAD.

## 11. Nguồn, provenance và kiểm tra toán

- Objective/masks: `qart/sft_trainer.py::update_sft`, `qart/policy.py::sft_loss`, `replay_kl.py::token_terms,masked_objective`, `qat_train.py`. Không sửa code training.
- Current empirical evidence: `AVG4_SESSION_REPORT.md`, `local_runs/qart-avg4-s42-20261205-a01/{report,independent_audit}.json`; 42.336 responses/14 exports, không thêm optimizer step. Baseline runtime cũ chỉ giữ trong báo cáo gốc.
- [ModelOpt QAT/QAD guide](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html): mô tả simulated quantization, frozen scales/updated weights và teacher-KL. Đây là tài liệu upstream đang thay đổi; mô tả run dựa trên pinned source/evidence của ta.
- [Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery, v3](https://arxiv.org/abs/2601.20088v3): dùng teacher full precision/KL cho quantized student; không coi thêm KL là novelty riêng của ta.
- [Ross, Gordon & Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html): cơ sở thận trọng với distribution shift trong sequential imitation. Bound (15) được suy ra ở đây với giả định coverage cụ thể, không gán cho bài đó một theorem LLM mà họ không phát biểu.

Các proof được viết trực tiếp ở trên. `check_qart_mathematics.py` kiểm tra bằng NumPy các identity, đạo hàm finite-difference, bound trên toy distributions và số liệu đọc lại từ report. **Numerical checks không thay chứng minh, không phải thí nghiệm ML mới.** Lệnh CPU:

```powershell
cd D:\Downloads\qart
python check_qart_mathematics.py --output runs/qart-math-20261205/CPU_CHECKS.json
```

Giữ lại các giới hạn: single-seed/pilot chưa bão hòa; reward/parser/horizon khác giữa collection và eval; calibration/runtime coupling; finite prefix coverage; chưa chứng minh bảo toàn hành vi hoặc ưu thế kinh tế/scale-up. Các giới hạn này không xóa tín hiệu thực nghiệm đã có, chỉ xác định đúng phạm vi của nó.
