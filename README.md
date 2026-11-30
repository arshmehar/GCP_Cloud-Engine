# GCP Compute Engine Lab: Diamonds Random Forest Regressor

This repo is my submission for the GCP Compute Engine lab. I followed the lab's 13 steps: create a VM, attach an SSD persistent disk, copy a model and dataset onto the disk, run it, then move the same disk to a CPU-optimised VM and compare. I used a **different dataset (Diamonds)** in place of the original Airbnb NYC data. All other changes from the original lab are listed below.

## Results

The same script and the same disk ran on both machines. Each machine ran the script 3 times.

| Machine | vCPU / RAM | Training time (runs) | Avg training | Avg inference | MSE |
|---|---|---|---|---|---|
| Standard: `e2-custom-2-4096` | 2 / 4 GB | 14.44, 14.36, 14.35 s | **14.38 s** | 0.28 s | 292,610.41 |
| CPU-optimised: `c2d-highcpu-2` | 2 / 4 GB | 8.48, 8.68, 8.36 s | **8.51 s** | 0.21 s | 292,610.41 |

**Observations**
- The CPU-optimised machine trained **about 1.7× faster** (14.38 s → 8.51 s) with the same vCPU count and memory. `e2` machines are general-purpose and cost-optimised. `c2d` machines are compute-optimised (AMD EPYC) and get more work done per core.
- The **MSE is identical on both machines**. `random_state` is fixed, so the model and its predictions are the same everywhere. A faster machine changes speed, not accuracy.
- RMSE ≈ **$541** on diamond prices that range from $326 to $18,823.
- Inference covers only 10,788 test rows, so it takes a fraction of a second on both machines. The gap there is small and partly noise.

## Changes from the original lab

| # | Original lab | This submission | Why |
|---|---|---|---|
| 1 | Airbnb NYC 2019 dataset (`AB_NYC_2019.csv`), predict `price` from 7 listing features | **Diamonds** dataset (`diamonds.csv`, 53,940 rows), predict `price` from 9 features (`carat, cut, color, clarity, depth, table, x, y, z`) | Use a different regression dataset. Source: [seaborn-data](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv). |
| 2 | Drop rows with missing values | No missing values, so no dropping. Ordinal-encode `cut`, `color` and `clarity` from worst to best grade (e.g. clarity `I1` → 0 … `IF` → 7) | The Diamonds grades are ordered categories and Random Forest needs numbers. |
| 3 | `RandomForestRegressor(n_estimators=100, random_state=42)` | Same, plus **`n_jobs=-1`** | The original trains on 1 core only, so a 2-vCPU machine was half idle and the comparison didn't use the hardware fully. |
| 4 | `requirements.txt` pins numpy 1.26.4, pandas 2.2.2, scikit-learn 1.4.2 | numpy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0 | The current Debian 13 image ships **Python 3.13**, and the old pins have no Python 3.13 wheels, so they fail to install. |
| 5 | `python3 -m venv env`, then `chown` on `mlops-disk/Lab1/env` | `sudo apt install python3.13-venv`, then a venv at `~/env` on each VM | Debian 13 doesn't include `ensurepip`, so the venv can't be created without this package. A venv in the home directory doesn't need the `chown` workaround. |
| 6 | Script reads `AB_NYC_2019.csv` from the current directory | Script reads `diamonds.csv` from its own folder and also prints the vCPU count | The run command works from any directory, and the output shows which machine produced it. |
| 7 | Assumes SSH (port 22) is reachable | Added a VPC firewall rule: ingress, TCP 22, source `0.0.0.0/0` | My project had no `default-allow-ssh` rule, so `ssh` timed out until I added one. |
| 8 | Step 9 detaches the disk while the VM is running | Run `sudo umount /mlops-disk` **before** detaching the disk and before stopping the VM | Detaching a mounted disk can corrupt the filesystem. |
| 9 | Step 12: "create a directory and mount the disk" | Explicitly **mount only, no `mkfs`** on the second VM | Running `mkfs` again would wipe the code and data copied in Step 6. |
| 10 | Run once per machine | Run 3 times per machine | Averaging gives a fairer timing comparison. |

## Steps performed

Placeholders: `<username>` is the VM username (taken from the SSH key comment) and `<EXTERNAL_IP>` comes from Compute Engine → VM instances.

**1–3. Standard VM + SSD disk.** Create a VM with a custom machine type (2 vCPU / 4 GB, `e2-custom-2-4096`) running Debian 13 in `us-central1-a`. Create a 10 GB **SSD persistent disk** in the same zone and attach it to the VM as an additional disk.

**4. SSH key.** Use an existing RSA key (`~/.ssh/id_rsa`). Paste `~/.ssh/id_rsa.pub` into the VM's **Edit → SSH keys**.

**Firewall (extra).** VPC network → Firewall → Create rule: ingress, allow, all instances, source `0.0.0.0/0`, TCP `22`.

**5. Format and mount the disk.**
```bash
ssh -i ~/.ssh/id_rsa <username>@<EXTERNAL_IP>
sudo mkfs.ext4 -F /dev/sdb
sudo mkdir /mlops-disk
sudo mount /dev/sdb /mlops-disk
sudo chown <username> /mlops-disk
```

**6. Copy this repo's files to the disk** (run from your laptop):
```bash
scp -i ~/.ssh/id_rsa -r GCP_ComputeEngine <username>@<EXTERNAL_IP>:/mlops-disk/Lab1_Diamonds
```

**7–8. Set up Python and run** (on the VM):
```bash
sudo apt-get update && sudo apt-get install -y python3.13-venv
python3 -m venv ~/env
~/env/bin/pip install -r /mlops-disk/Lab1_Diamonds/requirements.txt
~/env/bin/python /mlops-disk/Lab1_Diamonds/diamonds_random_forest_regressor.py
```

**9. Detach the disk and stop the VM.**
```bash
sudo umount /mlops-disk          # on the VM
# then in the console: VM → Edit → Additional disks → remove the disk → Save, then Stop the VM
# (CLI: gcloud compute instances detach-disk <vm> --disk=<disk> --zone=us-central1-a
#       gcloud compute instances stop <vm> --zone=us-central1-a)
```

**10–11. CPU-optimised VM + attach the same disk.** Create a `c2d-highcpu-2` VM (2 vCPU / 4 GB) in the **same zone**, because persistent disks are zonal. Use the same Debian 13 image and add the same SSH key. Then attach the existing disk.
```bash
gcloud compute instances create <vm2> --zone=us-central1-a --machine-type=c2d-highcpu-2 \
  --image-family=debian-13 --image-project=debian-cloud
gcloud compute instances attach-disk <vm2> --disk=<disk> --zone=us-central1-a
```

**12. Mount (no mkfs) and run.**
```bash
ssh -i ~/.ssh/id_rsa <username>@<EXTERNAL_IP_2>
sudo mkdir -p /mlops-disk && sudo mount /dev/sdb /mlops-disk && sudo chown <username> /mlops-disk
# then repeat the Python setup and run commands from steps 7–8
```

**13. Stop the CPU-optimised VM.** Run `sudo umount /mlops-disk`, then stop the VM in the console.

Both VMs are now stopped. The disk and the SSH firewall rule still exist. Delete them after grading to avoid ongoing charges.

## Files

| File | Purpose |
|---|---|
| `diamonds_random_forest_regressor.py` | Loads the data, encodes the grades, trains the Random Forest, prints training time, inference time and MSE |
| `diamonds.csv` | Diamonds dataset (53,940 rows) |
| `requirements.txt` | Python 3.13-compatible dependency pins |
