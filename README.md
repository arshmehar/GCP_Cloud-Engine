# GCP Compute Engine Lab: Predicting Diamond Prices

This is my submission for the GCP Compute Engine lab. I trained a model on a standard VM, moved the same disk to a CPU-optimised VM, and compared how fast it ran on each. I used the **Diamonds** dataset in place of the lab's Airbnb data.

## Results

I ran the script 3 times on each machine and averaged the results.

| Machine | vCPU / RAM | Avg training | Avg inference | MSE |
|---|---|---|---|---|
| Standard (`e2-custom-2-4096`) | 2 / 4 GB | **14.38 s** | 0.28 s | 292,610.41 |
| CPU-optimised (`c2d-highcpu-2`) | 2 / 4 GB | **8.51 s** | 0.21 s | 292,610.41 |

- The CPU-optimised machine trained **about 1.7× faster** with the same vCPUs and RAM.
- The MSE is identical on both machines because the random seed is fixed. A faster machine doesn't change the answer.
- RMSE is about **$541**, for prices that range from $326 to $18,823.

## What I changed

- **Dataset:** Diamonds (53,940 rows) in place of Airbnb NYC.
- **Encoding:** I converted cut, color and clarity to numbers, ranked worst to best.
- **Model:** I added `n_jobs=-1` so training uses both vCPUs. The original script used only 1.
- **Packages:** I updated `requirements.txt` because the old versions don't install on Python 3.13, which the current Debian 13 image ships.
- **venv:** I installed `python3.13-venv`, which Debian 13 needs before it can create a venv.
- **Firewall:** I added a rule allowing SSH on port 22, because my project had none.
- **Disk safety:** I unmounted the disk before detaching it, and I didn't reformat it on the second VM.

## How to run

```bash
# on the VM, after mounting the disk at /mlops-disk
sudo apt-get install -y python3.13-venv
python3 -m venv ~/env
~/env/bin/pip install -r /mlops-disk/Lab1_Diamonds/requirements.txt
~/env/bin/python /mlops-disk/Lab1_Diamonds/diamonds_random_forest_regressor.py
```

## Files

- `diamonds_random_forest_regressor.py`: trains the model and prints training time, inference time and MSE
- `diamonds.csv`: the dataset
- `requirements.txt`: package versions
