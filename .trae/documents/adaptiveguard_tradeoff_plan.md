# Kế Hoạch Rà Soát AdaptiveGuard, Delayed Attack, Và Quyết Định Có Cần Full Rerun

## Summary

Mục tiêu của kế hoạch này là:

1. Rà lại trade-off giữa `AdaptiveGuard` và `pFL-IDS`, đồng thời đặt chúng cạnh `FedAvg`, `Krum`, `Multi-Krum`.
2. Kiểm tra xem các run hiện có đã đủ đồng bộ theo setup mới hay chưa.
3. Rà code path `delayed_activation` vì đây là phần chưa được động tới trong vòng fix gần đây.
4. Quyết định có cần:
   - fine-tune `AdaptiveGuard`,
   - rerun canary,
   - hay rerun rộng hơn / full run cho các phương pháp chưa được chạy theo setup mới.

Kết luận planning hiện tại:

- **Chưa cần fine-tune `AdaptiveGuard` ngay** chỉ dựa trên các run mới nhất của `label_flipping` và `model_scaling`.
- **Có cơ sở để chuẩn bị rerun rộng hơn**, vì hiện tại các run trong `temp` đang ở trạng thái “setup mới không đồng đều”:
  - `label_flipping` và `model_scaling` của nhánh personalized đã mới
  - `delayed_activation` vẫn là run cũ
  - hầu hết baseline vẫn là run cũ
  - `benign_AdaptiveGuard` cũng cũ hơn các run personalized mới nhất
- **Nhánh `delayed_activation` cần được audit và nhiều khả năng phải rerun**, vì đây là scenario chưa được xác nhận lại sau chuỗi fix gần đây.
- Nếu mục tiêu là đồng bộ bảng/figure cuối bằng cùng một code path mới, thì **full rerun có giới hạn phạm vi** là hợp lý hơn “chắp vá số liệu” từ nhiều thế hệ run.

## Current State Analysis

### 1. Tình trạng thư mục `defense_results/temp`

Các run mới hơn theo setup hiện tại:

- `42_benign_pFL-IDS` — `7/12/2026 07:14`
- `42_label_flipping_AdaptiveGuard` — `7/12/2026 05:43`
- `42_label_flipping_pFL-IDS` — `7/12/2026 06:28`
- `42_model_scaling_AdaptiveGuard` — `7/12/2026 09:08`
- `42_model_scaling_pFL-IDS` — `7/12/2026 09:08`

Các run cũ hơn, chưa đồng bộ với setup mới:

- `42_benign_AdaptiveGuard` — `7/11/2026 23:05`
- toàn bộ baseline `FedAvg`, `Krum`, `Multi-Krum` ở các scenario — chủ yếu `7/8/2026`
- `42_delayed_activation_AdaptiveGuard` — `7/9/2026`
- `42_delayed_activation_pFL-IDS` — `7/9/2026`
- `42_delayed_activation_FedAvg/Krum/Multi-Krum` — `7/8/2026`

Ý nghĩa:

- Kết quả hiện tại chưa phải một benchmark hoàn toàn đồng nhất theo cùng code path.
- Nếu dùng để chốt bảng/figure cuối, sẽ có rủi ro “trộn run cũ và run mới”.

### 2. Trade-off hiện tại giữa hai phương pháp personalized

#### Label Flipping

- `AdaptiveGuard`
  - `macro_f1 ~ 0.7006`
  - `weighted_f1 ~ 0.9416`
  - `asr ~ 0.0309`
  - `detection_rate ~ 0.5467`
  - `fpr ~ 0.10`
- `pFL-IDS`
  - `macro_f1 ~ 0.7119`
  - `weighted_f1 ~ 0.9467`
  - `asr ~ 0.0248`
  - `detection_rate ~ 0.4067`
  - `fpr ~ 0.1371`

Đánh giá:

- `AdaptiveGuard` thua Macro-F1 khoảng `0.0113`, vẫn nằm trong ngưỡng chấp nhận được theo rule `F1-competitive`.
- `AdaptiveGuard` tốt hơn ở detection và false positives.

#### Model Scaling

- `AdaptiveGuard`
  - `macro_f1 ~ 0.6638`
  - `weighted_f1 ~ 0.9321`
  - `asr ~ 0.0251`
  - `avg detection_rate ~ 0.2333`
  - `avg false_positives ~ 2.18`
- `pFL-IDS`
  - `macro_f1 ~ 0.6934`
  - `weighted_f1 ~ 0.9390`
  - `asr ~ 0.0304`
  - `avg detection_rate ~ 0.2333`
  - `avg false_positives ~ 2.56`

Đánh giá:

- `AdaptiveGuard` thua Macro-F1 khoảng `0.0296`, vượt ngưỡng `0.02`.
- Nhưng `AdaptiveGuard` giữ `ASR` tốt hơn và `FPR`/false positives thấp hơn.
- Đây là scenario cần theo dõi kỹ nhất nếu muốn cân nhắc fine-tune.

### 3. So với các phương pháp còn lại

Ở `model_scaling`, các baseline cũ (`FedAvg`, `Krum`, `Multi-Krum`) đang có `global_f1` round-level cuối rất cao (`~0.946 - 0.949`) và `global_asr` khá thấp.

Điểm quan trọng:

- metric này đến từ `round_metrics.csv` cũ, không phải cùng kiểu final personalized evaluation như trong `evaluate_defense.py`.
- do đó nó là **tín hiệu cảnh báo**, chưa phải bằng chứng cuối cùng rằng `AdaptiveGuard` “thua hẳn”.

Tuy nhiên, khi ghép với thực tế rằng baseline chưa được rerun theo setup mới, thì:

- nếu muốn có bảng/figure cuối nhất quán,
- hoặc nếu muốn kết luận công bằng giữa 5 phương pháp,

thì cần tính tới **rerun lại các run cũ**.

### 4. Rà code path `delayed_activation`

Trong [`evaluate_defense.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/evaluate_defense.py):

- scenario `delayed_activation` dùng:
  - `split_alpha = 0.05`
  - attacker chỉ bắt đầu từ `start_round = 15`
- aggregator config hiện vẫn giống khung các scenario khác:
  - `c = 0.1`
  - `alpha = 0.6`
  - `penalty = -0.3`
  - `asr_weight = 0.3`
  - `warmup_rounds = 15`
  - `hard_filter_threshold = 0.3`
  - `asr_decay_threshold = 0.5`
  - `asr_decay_penalty = 0.3`

Trong [`src/client.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/src/client.py):

- attacker model-level chỉ kích hoạt khi `is_attacking_now` trở thành `True`
- đối với delayed activation, activation phụ thuộc `attack_start_round`

Ý nghĩa:

- code path delayed activation **đã được hưởng các fix chung** ở client/aggregation/evaluation,
  nhưng **chưa có bằng chứng run-level mới** cho thấy scenario này sạch sau loạt fix gần đây.
- vì vậy delayed activation là **ứng viên rerun bắt buộc** nếu muốn đồng bộ narrative cuối.

### 5. Các file chi phối quyết định

1. [`evaluate_defense.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/evaluate_defense.py)
   - `run_experiment(...)`
   - `summarize_detection_metrics(...)`
   - logic split theo scenario
   - final personalized evaluation

2. [`src/strategy.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/src/strategy.py)
   - `_select_detected_attackers_for_metrics(...)`
   - logging detection metrics

3. [`src/aggregator.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/src/aggregator.py)
   - `combined_score`
   - `hard_filter`
   - conservative attacker flagging
   - quorum fallback

4. [`src/client.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/src/client.py)
   - delayed attack activation
   - internal local metrics
   - model scaling manipulation

## Proposed Changes

### A. Audit code trước, chưa fine-tune ngay

#### Quyết định

Chưa fine-tune `AdaptiveGuard` ngay ở bước đầu.

#### Vì sao

- Dù `model_scaling` có chênh F1 vượt ngưỡng, nhưng `AdaptiveGuard` vẫn có lợi thế về `ASR` và `FPR`.
- Nút thắt lớn hơn hiện tại không phải chỉ là tuning, mà là **độ đồng nhất của benchmark cuối**.
- Nếu fine-tune ngay khi delayed activation và baseline còn là run cũ, sẽ khó biết improvement là thật hay chỉ do benchmark bị trộn thế hệ run.

#### Cách làm

Trước hết rà và chốt:

1. code path `delayed_activation`
2. danh sách run nào “cũ, không đồng bộ setup mới”
3. policy rerun tối thiểu để đồng bộ benchmark cuối

### B. Chuẩn bị rerun đồng bộ cho các run chưa theo setup mới

#### Quyết định

Kế hoạch ưu tiên sẽ là **rerun có chọn lọc nhưng đủ để đồng bộ benchmark cuối**, thay vì chỉ canary nhỏ như plan trước.

#### Các run cần đưa vào danh sách rerun ưu tiên

##### Nhóm 1: Bắt buộc rerun để đồng bộ nhánh Personalized

1. `42_delayed_activation_AdaptiveGuard`
2. `42_delayed_activation_pFL-IDS`
3. `42_benign_AdaptiveGuard`

Lý do:

- delayed activation chưa được xác nhận lại sau loạt fix mới
- benign AdaptiveGuard cũ hơn các run personalized mới khác

##### Nhóm 2: Bắt buộc rerun nếu muốn so sánh 5 phương pháp công bằng theo cùng setup mới

1. `42_benign_FedAvg`
2. `42_benign_Krum`
3. `42_benign_Multi-Krum`
4. `42_label_flipping_FedAvg`
5. `42_label_flipping_Krum`
6. `42_label_flipping_Multi-Krum`
7. `42_model_scaling_FedAvg`
8. `42_model_scaling_Krum`
9. `42_model_scaling_Multi-Krum`
10. `42_delayed_activation_FedAvg`
11. `42_delayed_activation_Krum`
12. `42_delayed_activation_Multi-Krum`

Lý do:

- hiện đều là run cũ `7/8`
- nếu giữ các run này, bảng/figure cuối sẽ vẫn là benchmark trộn giữa setup cũ và setup mới

#### Khuyến nghị về phạm vi rerun

Có 2 mức:

##### Mức tối thiểu để narrative của `AdaptiveGuard` đáng tin hơn

Rerun:

1. `benign + AdaptiveGuard`
2. `delayed_activation + AdaptiveGuard`
3. `delayed_activation + pFL-IDS`

Mức này đủ để:

- khóa lại toàn bộ 4 scenario cho `AdaptiveGuard`
- kiểm tra riêng delayed activation của nhánh personalized

##### Mức đầy đủ để chốt bảng/figure cuối đồng bộ

Rerun toàn bộ 4 scenario cho:

- `FedAvg`
- `Krum`
- `Multi-Krum`
- `pFL-IDS`
- `AdaptiveGuard`

Nhưng theo thứ tự ưu tiên:

1. `delayed_activation` cho cả 5 phương pháp
2. `benign_AdaptiveGuard`
3. toàn bộ baseline còn lại

### C. Chỉ fine-tune `AdaptiveGuard` sau khi delayed activation đã sạch

#### Quyết định

Nếu phải fine-tune `AdaptiveGuard`, chỉ làm sau khi:

1. delayed activation đã được rerun bằng setup mới
2. benchmark đã đủ đồng bộ để so lại trade-off

#### File mục tiêu nếu sau đó cần tuning

1. [`src/aggregator.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/src/aggregator.py)
   - tinh chỉnh `combined_score`
   - `hard_filter_threshold`
   - logic sau warm-up

2. [`src/strategy.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/src/strategy.py)
   - tuning `_select_detected_attackers_for_metrics(...)`
   - đồng bộ better metric-side detection cho delayed/model_scaling

3. [`evaluate_defense.py`](file:///c:/Users/dinhb/OneDrive/Desktop/New%20folder/personalised-federated-learning/evaluate_defense.py)
   - chỉ đụng nếu cần chuẩn hóa summarize detection metrics giữa các scenario

### D. Narrative cập nhật nếu không fine-tune

Nếu sau rerun đồng bộ mà trade-off giữ nguyên:

- `AdaptiveGuard` không nên được trình bày là top classifier về F1
- thay vào đó nên được trình bày là:
  - defense cân bằng hơn
  - `label_flipping`: detection tốt hơn, FPR thấp hơn
  - `model_scaling`: ASR thấp hơn, false positives thấp hơn
  - `delayed_activation`: phải đợi rerun mới chốt narrative chính thức

## Assumptions & Decisions

### Assumptions

1. Người dùng muốn ưu tiên tính nhất quán của benchmark cuối hơn là cố giữ các run cũ để tiết kiệm thời gian.
2. `delayed_activation` là scenario quan trọng cho narrative bảo vệ, nên không thể bỏ qua.
3. Rule đánh giá vẫn giữ:
   - fine-tune chỉ đáng cân nhắc nếu `AdaptiveGuard` thua hơn `0.02` Macro-F1

### Locked Decisions

1. Tập trung vào `AdaptiveGuard` là phương pháp chính
2. Ưu tiên kiểm tra delayed activation trước khi tuning
3. Nếu phải rerun rộng hơn, mục tiêu là **đồng bộ benchmark cuối bằng cùng một setup mới**

## Verification Steps

### Verification cho audit code delayed activation

1. Xác nhận trong `evaluate_defense.py`:
   - `split_alpha = 0.05`
   - attacker activation từ round `15`
2. Xác nhận trong `src/client.py`:
   - `is_attacking_now` chỉ bật sau `attack_start_round`
3. Xác nhận metrics sau rerun delayed activation:
   - `true_attackers` đúng
   - `client_id` về `0..19`
   - detection logs nhất quán

### Verification cho quyết định rerun tối thiểu

Nếu chỉ rerun mức tối thiểu, cần xác nhận:

1. `42_benign_AdaptiveGuard`
2. `42_delayed_activation_AdaptiveGuard`
3. `42_delayed_activation_pFL-IDS`

đều sạch và dùng được cho narrative personalized branch.

### Verification cho quyết định rerun full benchmark

Chỉ nâng lên rerun full 5 phương pháp nếu một trong các điều kiện sau đúng:

1. Cần đồng bộ toàn bộ bảng/figure cuối bằng cùng một code path mới
2. delayed activation rerun làm đổi narrative chính
3. có bất nhất mới trong summarize metrics giữa baseline và personalized runs

### Acceptance criteria để kết luận “không cần fine-tune AdaptiveGuard ngay”

Sau khi delayed activation đã được rerun:

1. `AdaptiveGuard` không bị thua hơn `0.02` Macro-F1 ở đa số scenario quan trọng
2. hoặc nếu thua ở một scenario, vẫn giữ được lợi thế rõ ở `ASR`, `FPR`, hoặc detection quality
3. benchmark cuối không còn trộn lẫn thế hệ run cũ/mới theo cách làm narrative mất tin cậy
