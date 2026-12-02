# LOG: 2026-12-02 full-depth sizing check

## 2026-12-02 20:00Z [agent, vis-experiment] Can aria-world use Nautilus's large cards? No (read-only)

- **How read (verified, 2026-12-02 ~20:00Z):** `kubectl get nodes -o json` (allocatable resources, labels, taints of every node whose `nvidia.com/gpu.product` names H200, H100, A100 or RTX PRO 6000) and `kubectl get resourcequota -n aria-world -o yaml`.
- **H200 NVL, H100 80GB, A100 (40 and 80 GB):** these nodes advertise the cards only as named resources (`nvidia.com/h200`, `nvidia.com/h100`, `nvidia.com/a100`); generic `nvidia.com/gpu` is 0 or absent on them. aria-world's ResourceQuotas `h200-limit`, `h100-limit`, `a100-limit` (and `gh200-limit`) set requests and limits to "0". So a pod of ours cannot get one. H200 nodes: hcc-nrp-sec-c1109.unl.edu (4, no taint), hd200-01.ts.fresnostate.edu (2, reservation fresno), k8s-h200-01.csus.edu (4, reservation nrp-llm).
- **RTX PRO 6000 Blackwell (96 GB):** named resource `nvidia.com/rtx6000bw` (no aria-world quota on it), but all three nodes carry other groups' reservation taints: bw6600-01 and bw6600-02.ts.fresnostate.edu (`nautilus.io/reservation=fresno:NoSchedule`, 4 each), gpu-03.csusb.edu (`reservation=csusb`, 2).
- **Meaning:** a free 30-layer run on Nautilus would need the namespace admin (the PI) to ask NRP for quota on one of these resources. Until then the sizing check and any 30-layer run go to paid compute.
