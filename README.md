# GCP Compute Engine Lab: Predicting Diamond Prices

This is my submission for the GCP Compute Engine lab. The idea of the lab is pretty simple: train a model on a regular VM, then move the exact same disk over to a CPU-optimised VM, run it again, and see how much faster it gets.

The original lab used an Airbnb NYC dataset. I swapped it for the **Diamonds** dataset to make it my own, and I ran into a few things along the way that I had to change to get everything working. I've listed those below.

## What I found

I ran the script three times on each machine so that one unlucky run wouldn't throw off the comparison.

| Machine | vCPU / RAM | Training runs | Avg training | Avg inference | MSE |
|---|---|---|---|---|---|
| Standard (`e2-custom-2-4096`) | 2 / 4 GB | 14.44, 14.36, 14.35 s | **14.38 s** | 0.28 s | 292,610.41 |
| CPU-optimised (`c2d-highcpu-2`) | 2 / 4 GB | 8.48, 8.68, 8.36 s | **8.51 s** | 0.21 s | 292,610.41 |

A few takeaways:

- **The CPU-optimised machine trained about 1.7× faster**, even though both machines had the same 2 vCPUs and 4 GB of memory. The `e2` family is built to be cheap and general-purpose. The `c2d` family (AMD EPYC) is built for compute-heavy work, and that shows up clearly here.
- **The error was exactly the same on both machines.** That makes sense: the random seed is fixed, so the model comes out identical wherever it runs. A faster machine gets you the answer sooner, but it doesn't change the answer.
- The model is off by about **$541 on average** (RMSE), for diamonds priced anywhere from $326 to $18,823. That's a pretty good fit.
- Inference only covers about 10,800 test rows, so it finishes in a fraction of a second on both machines. The difference there is small, and some of it is just noise.

## What I changed from the original lab

**I used a different dataset.** I replaced Airbnb NYC with the Diamonds dataset (53,940 diamonds, from [seaborn-data](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv)). The model predicts price from carat, cut, color, clarity, and the stone's measurements (`depth`, `table`, `x`, `y`, `z`).

**I turned the grade columns into numbers.** Cut, color and clarity are text grades with a natural order (clarity runs from `I1`, the worst, up to `IF`, the best), and a Random Forest needs numbers. So I mapped each grade to its rank, worst to best. The dataset has no missing values, so I dropped the step that removes empty rows.

**I let the model use both CPUs.** The original script never sets `n_jobs`, so scikit-learn trains on just one core, and half of each 2-vCPU machine sits idle. I added `n_jobs=-1` so the comparison actually tests the whole machine.

**I updated the Python packages.** The current Debian 13 image comes with Python 3.13, and the lab's pinned versions (numpy 1.26, pandas 2.2.2, scikit-learn 1.4.2) won't install on it. I moved to numpy 2.4.6, pandas 3.0.3 and scikit-learn 1.9.0.

**I installed one extra system package for the virtual environment.** On Debian 13, `python3 -m venv` fails until you install `python3.13-venv`. I also put the venv in my home folder (`~/env`), which avoided the `chown` workaround from the lab instructions.

**I opened port 22 in the firewall.** My first `ssh` attempt just timed out. It turned out my project didn't have the usual `default-allow-ssh` rule, so I added a firewall rule allowing TCP port 22.

**I unmounted the disk before detaching it.** The lab detaches the disk while the VM is running. I ran `sudo umount /mlops-disk` first (and again before stopping each VM), because pulling a disk out while it's mounted can corrupt it.

**I didn't reformat the disk on the second VM.** Step 12 just says to mount the disk. I want to point out that running `mkfs` again at that point would wipe out the code and data copied over in Step 6, so on the second VM I only mounted it.

**Small script tweaks.** The script finds `diamonds.csv` from its own folder, so it runs no matter which directory you're in. It also prints the number of vCPUs, so each output shows which machine produced it.

## How I ran it

In the commands below, `<username>` is your VM username (GCP takes it from the end of your SSH key) and `<EXTERNAL_IP>` is on the Compute Engine → VM instances page.

**Steps 1–3: Create the VM and the disk.** I created a VM with a custom machine type of 2 vCPUs and 4 GB (`e2-custom-2-4096`), running Debian 13 in `us-central1-a`. Then I created a 10 GB SSD persistent disk in the same zone and attached it to the VM.

**Step 4: Add an SSH key.** I already had a key at `~/.ssh/id_rsa`, so I pasted the public half (`~/.ssh/id_rsa.pub`) into the VM's **Edit → SSH keys** section.

**Extra step: Open the firewall.** Go to VPC network → Firewall → Create rule. Set it to ingress and allow, apply it to all instances, use source `0.0.0.0/0`, and allow TCP `22`.

**Step 5: Format and mount the disk.**
```bash
ssh -i ~/.ssh/id_rsa <username>@<EXTERNAL_IP>
sudo mkfs.ext4 -F /dev/sdb
sudo mkdir /mlops-disk
sudo mount /dev/sdb /mlops-disk
sudo chown <username> /mlops-disk
```

**Step 6: Copy the files over** (run this from your own laptop).
```bash
scp -i ~/.ssh/id_rsa -r GCP_ComputeEngine <username>@<EXTERNAL_IP>:/mlops-disk/Lab1_Diamonds
```

**Steps 7–8: Set up Python and run the model** (on the VM).
```bash
sudo apt-get update && sudo apt-get install -y python3.13-venv
python3 -m venv ~/env
~/env/bin/pip install -r /mlops-disk/Lab1_Diamonds/requirements.txt
~/env/bin/python /mlops-disk/Lab1_Diamonds/diamonds_random_forest_regressor.py
```

**Step 9: Detach the disk and stop the VM.** First unmount it on the VM:
```bash
sudo umount /mlops-disk
```
Then in the console, open the VM, click **Edit**, remove the disk under "Additional disks", save, and stop the VM. If you prefer the command line:
```bash
gcloud compute instances detach-disk <vm> --disk=<disk> --zone=us-central1-a
gcloud compute instances stop <vm> --zone=us-central1-a
```

**Steps 10–11: Create the CPU-optimised VM and attach the same disk.** The new VM has to be in the **same zone**, because a persistent disk can only attach to VMs in its own zone. I used the same Debian 13 image and added the same SSH key.
```bash
gcloud compute instances create <vm2> --zone=us-central1-a --machine-type=c2d-highcpu-2 \
  --image-family=debian-13 --image-project=debian-cloud
gcloud compute instances attach-disk <vm2> --disk=<disk> --zone=us-central1-a
```

**Step 12: Mount the disk (no reformatting!) and run it again.**
```bash
ssh -i ~/.ssh/id_rsa <username>@<EXTERNAL_IP_2>
sudo mkdir -p /mlops-disk && sudo mount /dev/sdb /mlops-disk && sudo chown <username> /mlops-disk
```
After that, I ran the same Python setup and run commands from Steps 7–8.

**Step 13: Stop the CPU-optimised VM.** Unmount the disk with `sudo umount /mlops-disk`, then stop the VM from the console.

Both VMs are stopped now. The disk and the firewall rule are still around, and I'll delete them once the lab is graded so they don't keep costing money.

## What's in this repo

| File | What it does |
|---|---|
| `diamonds_random_forest_regressor.py` | Loads the data, converts the grades to numbers, trains the Random Forest, and prints training time, inference time and MSE |
| `diamonds.csv` | The Diamonds dataset (53,940 rows) |
| `requirements.txt` | Package versions that install on Python 3.13 |
