# 5 · What happened in New York at midnight?

At 22:00 on New Year’s Eve, **1,233 rides started in Crown Heights North**. In the Times Square/Theatre District zone, the same dataset recorded **two**. If you were monitoring pickups, which number would make you stop and look? A busy street, a busy taxi zone and an unusual observation can be three different things.

You’ll train one PyTorch network to estimate how busy a zone should be **given what the rest of New York looks like at the same hour**. You’ll decide which errors it learns from, rank its largest misses, and use maps and public records to investigate what happened.

## How can a network learn without anomaly labels?

The trip archive tells us how many rides started in each zone. It has no column saying “something unusual happened here.” But we can hide a count we already know and see how well the rest of the city explains it. That gives us a training question with an answer in the data itself.

An **autoencoder** learns by trying to reconstruct an example it has seen. It has two halves. An **encoder** squeezes the input into a short list of numbers called an **embedding**. A **decoder** uses those numbers to rebuild the input. The bottleneck gives the network a reason to learn patterns shared by many examples.

Our version changes one thing: we cover up some pickup counts before the encoder sees them. The original counts are still in the dataset, so we already know the answers. This is a **denoising autoencoder**. Here the “noise” is missing information. If the decoder guesses badly, PyTorch adjusts the weights in both halves. Over many city hours, patterns that help recover missing zones get reinforced.

![A hidden taxi zone passes through the encoder and a 16-number bottleneck before the decoder reconstructs its pickups.](images/autoencoder.svg)

Suppose a hidden zone recorded **90 pickups** and the decoder expected **30**. The signed reconstruction error is **90 − 30 = +60 pickups**. A negative value means fewer pickups than expected. We’ll use the magnitude to rank candidates and keep the sign to understand each one. An unusually large error gives us a place and time to investigate.

## Train one network on New York

One trip tells us where one passenger started. To judge whether a neighbourhood is unusually quiet, we need to see what the **whole city was doing at the same time**. So we group trips by zone and hour. Each row becomes a snapshot of New York, with one pickup count per zone. The network will learn from thousands of these snapshots.

Prepare those maps in your Remote SSH terminal:

```bash
# Open the assignment folder on your LXC so Python can find the scripts.
cd /root/puc-mlops-workshop/05-reconstruct-a-city-map

# Create the .venv environment and install PyTorch and the other workshop libraries.
bash setup.sh

# Make this terminal use the Python interpreter and packages from .venv.
source .venv/bin/activate

# Count pickups per zone and hour in the trip files. Save the hourly maps in state/panel.npz.
python city.py
```

**What is one training example?** The DuckDB query in [city.py](city.py) turns twelve months of trip records into **8,784 hourly maps with 263 pickup counts each**. During training we hide about 15% of each map. A separate mask tells the encoder which counts are missing, so a quiet zone with zero pickups is still a valid observation.

### Your task · Decide which mistakes the network learns from

The decoder returns an estimate for every zone, even the ones it could see. If we give it credit for reproducing visible counts, it can earn a good score while still guessing badly in the places we covered up. Your first code change makes the training score reflect the job we actually care about.

Suppose we hide zones A and C and leave B visible. Which of these three errors should influence the next update?

| Zone | A | B | C |
| --- | ---: | ---: | ---: |
| Hidden from the encoder? | Yes | No | Yes |
| Scaled reconstruction error | 2 | 100 | 4 |

The numbers in the table are absolute errors after scaling. The training code reduces the weight of busier zones so they don’t dominate every update. Later, the map will show errors in actual pickups, which are easier to interpret.

**Predict the loss by hand.** Now run `python train.py --check-loss`. The starter averages all three errors and reports **35.33**. We want the mean over A and C, which is **3.0**. B’s error should have no influence on this update.

**Make the training loop use your rule.** Open [train.py](train.py) and edit the return line in `reconstruction_loss()`. You receive a tensor of errors and a Boolean tensor named `hidden` with the same shape. In PyTorch, `values[mask]` selects the entries whose mask is true. Select the hidden errors first, then take their mean. The training loop already calls this function for every batch.

<details><summary>Show the one-line solution</summary>

```python
return scaled_errors[hidden].mean()
```

</details>

Run the check again. Once it prints **Loss check passed**, train your network:

```bash
# Train one 16-feature autoencoder and save its best validation checkpoint in state/denoiser.pt.
python train.py
```

While the epochs run, follow one guess through [model.py](model.py). These three lines are the model’s forward pass:

```python
embedding = self.encode(visible, hidden, baseline, clock)
adjustment = self.scale * self.decoder(embedding)
return (baseline + adjustment).clamp_min(0)
```

The encoder gets a partial city map, a mask, the historical counts and the clock. It compresses them into **16 numbers per hour**. The decoder uses them to adjust each zone’s usual pickup count up or down. In the training loop, `loss.backward()` computes gradients from your loss, and `optimizer.step()` updates the weights.

**Are we testing on hours the model has already seen?** Every hour belongs to just one period. The first eight weeks establish history. We then **train** through September, use **October** to select the best checkpoint, and **test** that frozen checkpoint on November and December.

During the test, the model can see the zones still reporting at that hour. We hide the selected zones’ counts before inference and reveal them afterwards to score both methods. This tests whether the network can reconstruct a missing observation from the rest of the city.

**Check your result.** On the same **58,294 hidden zone-hours**, the historical median missed by **19.05 pickups** on average and the autoencoder by **12.43**. Where did the network still miss badly?

## Would you raise the alarm?

The test score tells us how far off the model was on average. Now put yourself in the position of someone receiving an alert. It’s Christmas Day in TriBeCa. At 21:00, **189 pickups** are recorded. The median for the previous eight Wednesdays at that hour is **672**. On a dashboard that compares only with history, that’s a shortfall of about 483 pickups. Before you alert anyone, what would you like to know about the rest of New York that evening?

```bash
python plot_case.py
```

Open `state/holiday-reconstructions.png` in VS Code. In each panel we hid the named zone for the whole day, one hour at a time. The network could see what other zones recorded in that same hour. It has no Christmas or New Year’s Eve indicator. **Trace the blue observations first**, then see which estimate follows them.

![Three daily pickup curves. The network follows a quiet Christmas in TriBeCa and a New Year’s Eve surge in Crown Heights. Both estimates miss the Times Square shortfall that evening.](images/holiday-reconstructions.png)

1. **TriBeCa, Christmas Day.** The historical curve rises through the afternoon. Does the blue curve follow it? At 21:00 the network estimates **179**. Would you still flag 189 as an unusual local count? Check whether your interpretation holds for the whole day using the daily mean absolute errors printed in the terminal.
2. **Crown Heights North, New Year’s Eve.** Follow the curves from 17:00 onwards. At 22:00 history says **355**, the network says **1,132**, and the zone records **1,233**. The increase is real. What changes is how surprising it looks once you take the rest of the city into account.
3. **Times Square, exactly the same hour.** If the rest of the city tells you that tonight is busy, what would you predict here? Now read the bottom panel: **2 recorded**, against **780** from history and **837** from the network. Which of the two neighbourhoods would you investigate first? Keep that choice in mind when we check the city’s street-closure notice below.

We selected the first two zone-days by looking for sustained improvements over history in the held-out data. They illustrate when citywide context helps. The third is a counterexample from the same evening. For average performance across the test set, use the score from training.

**Try a day we didn’t pick.** Change the zone ID or date below and open the PNG named in the terminal. The training curve is saved separately in `state/training-curve.png`.

```bash
python plot_case.py --zone 61 --date 2024-12-24
```

## Which local surprises remain across the whole city?

We knew to look at Christmas and New Year’s Eve. Someone monitoring pickups on an ordinary shift has no shortlist of dates or neighbourhoods. Let’s give that person five places to start: scan every held-out hour and rank the gaps by size, so both a sudden surge and an unexpected shortfall can surface.

```bash
python scan.py
```

Look at the ranking in [scan.py](scan.py):

```python
gap = (actual - expected).numpy()
order = np.argsort(-np.abs(gap).ravel(), kind="stable")[:5]
```

The first line keeps the sign so you can distinguish surges from shortfalls. The second puts the largest differences first, regardless of direction. The scanner hides one zone at a time, keeping all other observations from that hour visible. It ranks **384,769 zone-hours** by absolute error and writes the top five to `state/top-five.csv`. These are the largest differences in **numbers of rides**, so high-volume zones have more opportunity to appear. Two consecutive hours can belong to one event.

<details><summary>Compare your five with our run on machine 13</summary>

| New York local time, 2024 | Zone | Recorded | Expected | Gap |
| --- | --- | ---: | ---: | ---: |
| 22 Nov, 00:00 | LaGuardia Airport | 1,439 | 315 | +1,124 |
| 12 Dec, 01:00 | LaGuardia Airport | 996 | 24 | +972 |
| 6 Dec, 00:00 | LaGuardia Airport | 1,322 | 379 | +943 |
| 31 Dec, 22:00 | Times Sq/Theatre District | 2 | 837 | −835 |
| 31 Dec, 21:00 | Times Sq/Theatre District | 2 | 771 | −769 |

</details>

**Two pickups in Times Square on New Year’s Eve?** Before reading on, think about what the dataset counts. How could a street full of people produce almost no recorded pickups?

### Put the neighbourhood back into the picture

The ranking gives us a time and a zone, but it drops the streets around it. Suppose cars couldn’t pick people up inside Times Square. **What would you look for just outside the zone?** Open the map to see whether nearby zones recorded more pickups than expected in the same hour. Then compare your explanation with the public records below.

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8002
```

Leave this terminal running while you explore. When you finish, press `Ctrl+C` here to stop the server. Open `http://10.26.50.N:8002` in your browser, replacing `N` with your LXC number. The map opens on the LaGuardia peak. **Orange** means more pickups than expected, **blue** means fewer. Switch to *Historical median* and watch which zones change colour.

Now select **31 December at 22:00** and click **Times Sq/Theatre District**. Inspect the zones around it. Does the map support the idea that pickups shifted nearby? A map of trip origins can give you supporting clues. It can’t tell you the route an individual passenger walked.

![The interactive anomaly map at midnight on November 22, with LaGuardia selected.](images/pickup-anomalies.png)

### What happened in Times Square and at LaGuardia?

The city announced traffic detours around Broadway and Seventh Avenue ahead of the celebration, expanding them at 11:00 that morning. Restricted vehicle access is a plausible explanation for the shortfall. A passenger walking a few blocks to book a ride might even appear in a different zone. [NYC’s 2024 street-closure notice](https://www.bers.nyc.gov/assets/cecm/downloads/pdf/2024-nye-street-closures_final.pdf)

Can we check the airport story too? The National Weather Service recorded **0.73 inches of precipitation at LaGuardia by 16:00 on 21 November**, the afternoon before the midnight peak. Rain gives us a lead. Flight records let us test part of it. [National Weather Service station report](https://mesonet.agron.iastate.edu/wx/afos/p.php?e=202411212139&pil=CLILGA)

We checked US Bureau of Transportation Statistics records for reporting carriers scheduled to arrive at LaGuardia between 18:00 and midnight on 21 November. **Sixteen flights arrived between 23:00 and 00:59 at least an hour late.** The same filter finds two flights the previous Thursday, but seventeen the Thursday before that. Late arrivals make the pickup surge plausible. They also give us a follow-up question: did pickups surge on 7–8 November too? Each file counts a different thing, and we cannot link individual riders to flights. [BTS November 2024 on-time flight records (ZIP)](https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_11.zip)
