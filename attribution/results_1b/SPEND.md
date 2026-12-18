# Spend on rented machines

Rule (Iris, 2026-12-10): pause and tell her at every $20 (20, 40, 60, ...). At a pause, running jobs finish, nothing new is
launched, and work continues only on her go-ahead. Four GPUs of 48 GB.

| Date (PT) | Machine | Hours | Cost | Total | Note |
|---|---|---|---|---|---|
| 2026-12-10 | none | 0 | $0.00 | $0.00 | Nothing rented yet. `.env` has no `VAST_API_KEY` |
| 2026-12-10 21:40 | Vast instance 65225456 (team spar-localization): 4 × RTX 4090 48 GB, host 647743, machine 150596, California, 150 GB disk, $1.98/h plus bandwidth | running | | | Rented by Iris from the console about 21:40 PT (the card showed 52 s of uptime at 21:41). First pause at $20 = about 10.1 h = about 07:45 PT on 2026-12-11. The laptop's API key is the personal account and can't see this instance, so cost is tracked as price × time |
| 2026-12-10 21:58 | same | | | about $0.60 so far | Setup and smoke test 21:44 to 21:55 (10 min). Four lanes launched 21:58 |
| 2026-12-11 00:25 | same | 2.75 h since 21:40 | about $5.45 | about $5.45 | Price × time; the laptop's key can't read the team account. Second to fourth windows queued (N2 to N9); the $20 line is at about 07:45 PT |
| 2026-12-11 11:15 PT | about $26.90 (13.6 h at $1.98/h) | All lanes finished by 06:49 PT, before the 07:45 stop marker; the machine has been idle since (about $8.70 of the total). Past the $20 line by about $6.90 with nothing running. Results pulled to the laptop. Told Iris; waiting for her word on stopping the instance. |
| 2026-12-12 18:15 PT | Vast, 4 × RTX 4090 48 GB (host 647743), $1.927/h plus bandwidth, proxy SSH port 32879 at ssh4.vast.ai | running | | $26.90 + today | Rented by Iris about 18:15 PT for window 7 (`lab1b/lanes_window7.txt`). Cap for today: $10 (Iris). Stop file at 4.25 h = about 22:30 PT; Iris to destroy the instance after the pull. Cost tracked as price × time (the laptop key cannot read the team account) |
| 2026-12-12 20:32 PT | same instance (ID 65555199) | 2.1 h since about 18:27 PT | about $4.05 | about $30.95 | Correction to the row above: the machine came up about 18:27 PT, not 18:15. Runner: 1.63 h, $3.15 by its own count (02:37 to 04:15 UTC); one failed step (Layer-3 reset, out of memory, two resets on one GPU) rerun alone, done 20:27 PT; `31_dw_precision` about 1 min. All results pulled and checked on the laptop. Nothing is running. **Iris to destroy the instance**; it bills $1.93/h until then. Under today's $10 cap |
