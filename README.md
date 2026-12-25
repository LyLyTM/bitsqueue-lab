# bitsqueue-lab

Kênh timing qua hàng đợi với ngân sách gói cứng (bits through queues
with a hard packet budget), bản rời rạc hoá exact ở quy mô nhỏ: dung
lượng Shannon và Rényi có **công thức đóng**, bão hoà theo ngân sách,
xác suất giải mã đúng của codebook hữu hạn, feedback, và các ablation
quan sát.

**English summary.** Exact small-scale discretisation of the packet-budget
timing channel: `H` time slots, at most `N` identical packets injected,
geometric service with probability `p` per slot, receiver sees only the
departure pattern. Headline: the Rényi capacity of every order has the
closed form `C_alpha(H,N) = log2 sum_{k<=N} C(H,k) b_alpha^k` with
`b_alpha = [p^alpha/(1-(1-p)^alpha)]^(1/(alpha-1))`, verified against
Blahut–Arimoto / mirror-ascent numerics and an exact radius identity
`D_alpha(W_x || Q_N) = C_alpha` for every schedule `x`. Capacity
saturates exactly at `N = H` for finite horizon and asymptotically at
budget rate `gamma* = b/(1+b)` per slot (0.2 at `p = 1/2`, the discrete
analogue of the continuous `mu/e` saturation). Feedback enlarges the law
set (127 vs 22 laws at `H=6, N=2`) and improves finite codebooks but not
the capacity of the adaptive family. Pure standard library; 22 unit
tests; benchmark of 10 tables in about a minute.

## Nguồn và phạm vi

- Bài báo: Songtao Feng, Chen Gong, Wenyi Zhang, *Bits Through Queues
  With a Hard Packet Budget*, arXiv:2612.40354 (nộp 24/12/2026),
  https://arxiv.org/abs/2612.40354
- Chỉ đọc abstract. Khẳng định của tác giả (chưa tái lập): kênh timing
  liên tục — bơm tối đa `N` gói giống hệt vào hàng đợi mũ tốc độ `mu`,
  người nhận chỉ thấy thời điểm gói rời hàng đợi tới hạn `T` — có bán
  kính thông tin Shannon và Rényi xác định cho mọi `T, N` bằng cách
  khớp luật rời hàng đợi ở tốc độ dịch vụ thích hợp không feedback;
  với ngân sách tuyến tính `N = floor(Gamma T)` có số mũ lỗi từ tốc độ
  tới hạn tới dung lượng và số mũ giải mã đúng trên dung lượng, có
  hoặc không feedback; dung lượng bão hoà tại `Gamma = mu/e` nhưng
  ngân sách lớn hơn vẫn tăng xác suất giải mã đúng theo hệ số mũ ở tốc
  độ bản tin đủ cao; xấp xỉ Gauss gần dung lượng và độ lệch vừa trên
  dung lượng cho mọi ngân sách tăng.
- Lab tự rời rạc hoá: thời gian cắt thành `H` khe; mỗi khe bơm số gói
  tuỳ ý, tổng tối đa `N`; sau khi bơm, nếu hàng đợi không rỗng một gói
  rời với xác suất `p` (dịch vụ hình học, bản rời rạc của dịch vụ mũ);
  người nhận thấy mẫu bit rời hàng đợi độ dài `H`. Công thức bán kính
  thông tin/số mũ gốc, chế độ `Gamma = mu/e` liên tục và xấp xỉ Gauss
  cần toàn văn; lab không tái lập chúng, chỉ kiểm chứng bản rời rạc
  tương ứng.

## Phát hiện chính

### 1. Luật rời hàng đợi: chỉ lịch trình tập con mới quan trọng

Số luật rời phân biệt đúng bằng `sum_{k<=N} C(H,k)` (kiểm H=4,5,6 mọi
N; H=8 phía tập con): mọi lịch trình cho cùng luật với một lịch trình
0/1 (mỗi khe tối đa một gói), và các tập con khác nhau cho luật khác
nhau. Ví dụ burst `(2,0,0,0)` và spread `(1,1,0,0)` có luật identical
exact — gói bơm vượt quá khả năng phục vụ của các khe còn lại không
để lại dấu vết nào ngoài việc hàng đợi chắc chắn không rỗng.

### 2. Công thức đóng cho dung lượng Shannon và Rényi mọi bậc

Đặt `b_alpha = [p^alpha / (1 - (1-p)^alpha)]^(1/(alpha-1))`
(giới hạn alpha→1: `b = p(1-p)^((1-p)/p)`; alpha=∞: `b = p`;
p=1/2: b=1/4 tại alpha=1, b=1/3 tại alpha=2). Khi đó

```
C_alpha(H, N) = log2 sum_{k=0}^{min(N,H)} C(H,k) b_alpha^k .
```

Kiểm chứng ba phía: Blahut–Arimoto (KKT gap < 1e-6) khớp công thức
tới ~1e-14 tại p=1/3, 1/2, 2/3; mirror-ascent Rényi khớp tại
alpha=0,5/1,5/2/3/∞; và đẳng thức bán kính
`D_alpha(W_x || Q_N) = C_alpha` đúng cho **mọi** lịch trình x
(spread < 2e-15 trên 84 lịch trình H=6, N=3), trong đó output tối ưu
`Q_N(y) ∝ b_alpha^|y|` với `|y| <= N`. Đây là bản rời rạc của mẹo
"khớp luật rời hàng đợi ở tốc độ dịch vụ thích hợp" trong abstract:
với `r = b/(1+b)`, `Q_H = Bernoulli(r)^H` là luật rời của hàng đợi
bão hoà có xác suất dịch vụ r, và đóng góp phân kỳ Rényi mỗi khe bằng
nhau dù hàng đợi rỗng hay không đúng khi
`p^alpha b^(1-alpha) + (1-p)^alpha = 1`. Hệ quả: `E0(rho) =
rho C_{1/(1+rho)}` (cutoff rate tại rho=1 bằng C_{1/2}, kiểm số),
và một gói duy nhất cho `2^C = 1 + H b` (p=1/2: `1 + H/4`).

### 3. Bão hoà: N = H hữu hạn, gamma* = r tiệm cận

Dung lượng bão hoà **đúng** tại `N = H` (ngân sách thừa không tạo
luật mới), `C_sat = H log2(1+b)` tuyến tính theo H. Nhưng bão hoà
hiệu dụng đến sớm hơn nhiều: tại H=12, p=1/2, N=3 đã đạt 91% dung
lượng bão hoà, N=5 đạt 99,3%. Theo tốc độ ngân sách gamma=N/H với
H=200: dung lượng/khe là 0,1732/0,2559/0,2992/0,3175/0,3217 tại
gamma=0,05/0,1/0,15/0,2/0,25 so mức bão hoà 0,3219 — ngưỡng tiệm cận
`gamma* = r = b/(1+b) = 0,2` tại p=1/2, bản rời rạc của ngưỡng
`mu/e` liên tục (0,1839 nếu đồng nhất mu=p). Dưới gamma* tốc độ bị
chặn bởi số hạng trội `h(gamma) + gamma log2 b` của tổng nhị thức
cắt cụt; trên gamma* ngân sách thêm gần như vô ích cho dung lượng.

### 4. Giải mã đúng ở tốc độ cao: ngân sách vẫn giúp sau bão hoà dung lượng

Xác suất giải mã đúng tối ưu `P_c` (exact bằng tìm kiếm tập con khi
khả thi, greedy+swap là cận dưới còn lại), H=6, p=1/2: M=2 đạt
127/128 ngay từ N=1 (rỗng vs bão hoà); M=4 bão hoà 0,9102 từ N=2;
M=8 tăng 0,6719 (N=2) → 0,7070 (N=3) rồi đứng yên; M=16 tăng
0,4375 → 0,4854 → 0,4951 tại N=2/3/4; M=32 chỉ có từ N=3 (0,3008)
lên 0,3125 tại N=6; M=64 cần N=6, `P_c = 0,1780`. Tức ngân sách vượt
điểm bão hoà dung lượng hiệu dụng vẫn mua được xác suất giải mã đúng
ở tốc độ bản tin cao — hiện tượng abstract nêu cho kênh liên tục —
nhưng trong bản rời rạc nó dừng hẳn tại N=H vì không còn luật mới.
Cận số mũ giải mã đúng
`P_c <= min_{alpha>1} 2^{-((alpha-1)/alpha)(log2 M - C_alpha)}`
khá sát: M=32 cho cận 0,3186 so P_c greedy 0,3008.

### 5. Feedback: thêm luật, không thêm dung lượng (trong họ thích ứng), có thêm P_c

Mọi chiến lược giữ hàng đợi không rỗng tới khi hết ngân sách cho
**cùng một** luật rời bất kể mức hàng đợi mục tiêu (1/2/3/∞) — quá
trình rời chỉ thấy "rỗng hay không". Họ thích ứng hai gói (gói thứ
hai bơm tại khe phụ thuộc việc gói đầu đã rời chưa) tại H=6, N=2 có
127 luật phân biệt so 22 luật không feedback, nhưng dung lượng của
họ đúng bằng dung lượng không feedback 1,781360; trong khi codebook
hữu hạn tốt hơn thật: P_c M=4 là 0,9141 so 0,9102 exact không
feedback, M=8 là 0,6875 so 0,6719. Đẳng thức bán kính cũng áp cho
mọi chiến lược feedback (đóng góp mỗi khe không đổi), nên feedback
không vượt được trần `H log2(1+b)`; và khi N<H, trần đó không đạt
được kể cả có feedback vì số gói rời tối đa N trong khi
Bernoulli(r)^H đặt khối lượng lên >N lần rời.

### 6. Ablation quan sát và độ tán sắc

Tại H=6, N=3, p=1/2: mẫu rời đầy đủ C=1,9069 bit; chỉ đếm theo khối
2 khe 1,8484; khối 3 khe 1,7714; chỉ tổng số gói rời 1,5211 — thời
điểm rời chịu lực nhưng phần lớn thông tin nằm ở số lượng. Ngược lại
thấy độ dài hàng đợi mỗi khe cho C=4,0041, hơn gấp đôi; dịch vụ xác
định p=1 cho C=log2(42)=5,3923 không lỗi (mẫu rời = tập con bơm).
Độ tán sắc (phương sai mật độ thông tin tại tối ưu) H=6:
1,2000/1,9636/2,3000 tại N=1/2/3; xấp xỉ chuẩn kiểu độ dài khối hữu
hạn ở H=6 rất tệ (P_e dự đoán 0,52–0,92 so thực 0,09–0,51) vì dung
lượng tổng chỉ ~1,9 bit — chế độ Gauss của bài báo cần H lớn.

## Cách chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 10 bảng, ~1 phút
```

Thư viện chuẩn thuần. Luật kênh exact bằng `Fraction`; dung lượng số
bằng Blahut–Arimoto (kèm chứng chỉ KKT gap) và mirror-ascent cho
Rényi/E0, đối chiếu công thức đóng.

## Việc tiếp theo (v0.2)

- Đọc toàn văn đối chiếu công thức bán kính/số mũ gốc, ngưỡng mu/e và
  xấp xỉ Gauss; giới hạn khe → 0 của công thức đóng rời rạc.
- Chứng minh hình thức đẳng thức bán kính và tính tối ưu Q_N cho mọi
  alpha (hiện kiểm số + phác thảo mỗi khe); công thức đóng cho phân
  phối input tối ưu q (H=4 giải exact hệ tuyến tính cho q hữu tỉ mẫu
  số 625, chưa có dạng đóng).
- Feedback tối ưu thật (DP cây quyết định) tại H nhỏ so họ thích ứng;
  codebook exact M=8,16 bằng branch-and-bound.
- Nhiều máy chủ / dịch vụ phụ thuộc độ dài hàng đợi; gói phân biệt
  được; hạn chót mềm (quan sát sau H).
