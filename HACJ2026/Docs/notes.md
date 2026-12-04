# Notes - Projet Airbus Corrosion

## Cas d'utilisation

### Problème
- Mécontentement des airlines
- Corrosion plus rapide que prévu
- Site checks des avions : visites régulières pour changer des pièces d'avions, etc.
- Malheureusement, les avions ont des problèmes avant ces visites (en opération)

## Problem Statement

### Corrosion des ailes
- Datasets sur lesquels on va travailler (data science)
- Use case opérationnel permettant de gagner beaucoup d'argent

### Sur les avions
**Why:** 
- Too many corrosion cases
- Poor comparison to the competition
- Cost of corrosion maintenance
- Maintaining airworthiness

**What:** 
- Maintenance planning
- Inspection intervals, etc.

## Datasets (anonymisés)

### Types de données
- **Corrosion events:** logbooks, tech requests, and historical maintenance records
- **Environment:** parking conditions via METAR and Copernicus satellite data
- **Aircraft activities:** flight radar

### Contexte environnemental
- Envoi message : "J'ai corrosion, qu'est-ce que je fais ?"
- Sur le monde, cela varie (corrosion) entre 0.1x to 6x baseline levels
  - À cause de : qualité de l'air, pollution, SO2, NO2, sel, etc.
- **METAR** = Meteorological data

## Observations opérationnelles

### Process
- Visual evidence → corrosion obs → landing phase → take-off phase
- Pour chaque avion : l'environnement mensuel + durée durant laquelle l'avion est resté au sol

### Flight Radar
- Pour savoir quand les avions sont au sol, on utilise le dataset flight radar
- Durant COVID, on a vu que les avions arrêtés longtemps commençaient à casser
- Corrosion des aéroports extrêmement variable (1 comme moyenne donc on aura : 0.1x jusqu'à 6x)

## Stratégie d'inspection

- Inspections moins fréquentes permettent de gagner de l'argent si on trouve des zones moins corrosives pour garer les avions
- Predicted corrosion over time looks like arc tangent but starts from 0 all the way to 100

### Timeline de corrosion
- **First part:** corrosion-free initial month 0 near zero
- **Après month 8:** 15% risk
- **Month 28:** 75%
- **Donc:** la corrosion, dès que cela commence, c'est exponentiel après

## Objectif du projet

### Données
- Avions à partir de 2014
- Rajouter colonne au fichier test : la probabilité que si je regarde, je trouve de la corrosion

### Critères de succès
- Pour gagner 2 ans avant corrosion, il faut que notre solution donne 0%
- Après la corrosion, on doit dire 100%

## Contexte business

### Pression des airlines
- Airlines ont mis la pression à Airbus disant : "On veut pas que les avions corrodent, débrouillez-vous"
- Avion fait toujours le même circuit à peu près, environnement toujours à peu près le même
- Si possible, prédire la corrosion en fin de vie des avions permet de résoudre les problèmes et de gagner de l'argent

### Knowledge as value
Le problème c'est un à traiter au niveau business. Ce qui intéresse Airbus, c'est de dire voilà le problème réellement pour qu'ils luttent contre ce truc là. Se produit : expliquer réellement pourquoi cette corrosion arrive pour le pitch.

Overview
Create a predictive model to estimate corrosion risk at a specific inspection date by analyzing the aircraft's age, cumulative environmental exposure, and the ground-to-flight ratio prior to that date. You have to use IBM Bob to develop your solution.

Start

5 hours ago
Close

an hour to go
Description


For further details : https://drive.google.com/drive/folders/1CH-IRP7JUyv0-Jye8GbR8gXpwaX18W97?usp=share_link

Datasets

You are provided with three files:

environment_training.csv — monthly ground-parking environmental data (METAR weather, Copernicus aerosols & pollutants) for training aircraft.

corrosions_training.csv — first corrosion observation dates for those aircraft.

environment_test.csv — the same environmental data for the 2014 test fleet.

Evaluation
Submissions are ranked using the Brier score (same notation as in the slides):

The lower the score, the better (a constant 0.5 prediction scores 0.25).
The eight highest-ranked teams will then be invited to pitch their solutions to the jury.

Evaluation
For the eight highest-ranking teams invited to pitch their solution (based on the Brier score of their submission) :

Business impact (/20)
The solution directly addresses the problem and delivers actionable, relevant insights.
The team demonstrates awareness of real-world constraints (cost reduction, etc).
Recommendations or conclusions are realistic and could be implemented in a business context.
Data processing & tool proficiency (/15)
Data processing steps are rigorous, well-justified, and free of major errors.
The team demonstrates a clear command of the tools (IBM Bob), libraries, and methods used.
The code is well-organized, readable, and avoids unnecessary complexity.
This criteria can include Brier score performance if the jury deems it pertinent.
Presentation quality (/15)
Results and visualizations are clear, well-structured, and easy to interpret.
The narrative flows logically from problem to solution, with appropriate level of detail.
The presentation is polished, within the allotted time, and adapted to the audience.
Total (/50)

Dataset Description
The problem
Corrosion is a progressive phenomenon that depends heavily on the environment an aircraft is exposed to on the ground: humidity, sea salt, pollutants, temperature, time spent parked, and more. Your mission: predict an aircraft's corrosion risk from its environmental exposure history.

What you have to do
For every aircraft and every month in the test set, estimate a corrosion probability (corrosion_risk), between 0 and 1.

The data
You are given three files:

environment_training.csv
The monthly environmental history of 758 aircraft (delivered between 2015 and 2024). One row = one aircraft (aircraft_id) in a given month (year_month), with around thirty variables: weather (temperature, humidity), aerosols (sea salt, dust, sulfates…), gaseous pollutants (ozone, NOx, SO₂…) and parking time. This is your raw material for training a model.

corrosions_training.csv
For those same training aircraft, the date of first observed corrosion (observation_date). You build your target from these dates (see "How to build the target" below).

environment_test.csv
The same monthly environmental history, for 142 aircraft delivered in 2014. These are the aircraft you must predict on. You do not have their observation dates — that's the whole challenge.

How to build the target (corrosion_risk)
The official convention, set by Airbus, relies on two reference points per aircraft:

the month of the corrosion observation → corrosion_risk = 1;
the month exactly 24 months earlier → corrosion_risk = 0 (assumption: no corrosion two years before the observation, reflecting the non-linear nature of the phenomenon).
On the training set, you can therefore reconstruct these (1 / 0) pairs from corrosions_training.csv and train your model to tell a "healthy" environment apart from an "at-risk" one.

Submission
You predict a corrosion_risk for every row of environment_test.csv (each aircraft × month). Your submission file must contain the same rows as sample_submission.csv, with two columns:

id,corrosion_risk
894378_2018-08,0.87
894378_2016-08,0.04
...
id: the row identifier, in the format aircraft_id_year_month (same as in sample_submission.csv).
corrosion_risk: your predicted probability (between 0 and 1).
You don't know which months are actually scored, so predict a calibrated probability for the whole monthly history of each aircraft.

Evaluation
Submissions are scored with the Brier Score (mean squared error between the predicted probability and the actual 0/1 outcome):


The score is computed only on the reference points described above: for each test aircraft, the month of corrosion observation (true value = 1) and the month 24 months earlier (true value = 0). All other rows of your submission are required for the format but are ignored when scoring.

The lower the score, the better. A constant prediction of 0.5 gives 0.25 — that's the baseline to beat.

Public leaderboard: computed continuously on half of the reference points during the challenge.
Private leaderboard: computed on the other half, revealed at the close — this is what determines the final ranking. Be careful not to overfit the public score.
Tips to get started
Reconstruct the (1 / 0) pairs of the training set from the observation dates.
Match each date to its environmental features in environment_training.csv.
Train a classifier that returns a probability (not just 0 or 1) — the Brier score rewards well-calibrated probabilities.
Apply your model to every row of environment_test.csv and submit the full file.
Good luck! 🚀

Files
3 files

Size
56.2 MB

Type
csv

License
Apache 2.0

corrosions_training.csv(20.06 kB)

4 of 4 columns


observation_date

aircraft_delivery_year

aircraft_delivery_month

aircraft_id
DateTime	Count
10/19/2016 - 10/04/2017	7
10/04/2017 - 09/19/2018	8
09/19/2018 - 09/04/2019	21
09/04/2019 - 08/19/2020	28
08/19/2020 - 08/05/2021	67
08/05/2021 - 07/21/2022	98
07/21/2022 - 07/06/2023	105
07/06/2023 - 06/20/2024	126
06/20/2024 - 06/05/2025	191
06/05/2025 - 05/22/2026	139
2016-10-19
2026-05-22
Label	Count
2015.00 - 2015.90	157
2015.90 - 2016.80	155
2016.80 - 2017.70	118
2017.70 - 2018.60	149
2018.60 - 2019.50	139
2019.50 - 2020.40	33
2020.40 - 2021.30	10
2021.30 - 2022.20	20
2022.20 - 2023.10	7
2023.10 - 2024.00	2
2015
2024
6.50 - 7.60
Count:
79
Label	Count
1.00 - 2.10	94
2.10 - 3.20	73
3.20 - 4.30	74
4.30 - 5.40	67
5.40 - 6.50	87
6.50 - 7.60	79
7.60 - 8.70	40
8.70 - 9.80	47
9.80 - 10.90	61
10.90 - 12.00	168
1
12
790

unique values
2021-11-11
2015
11
952a92
2021-12-21
2015
12
9a0b74
2022-06-01
2017
2
11725a
2019-11-05
2016
1
e8929a
2024-10-10
2018
10
f7835d
2025-08-18
2019
12
1ec930
2020-11-23
2015
3
8ae29c
2025-05-28
2017
12
71d73e
2025-08-02
2016
2
9d4e45
2020-11-12
2016
12
53ac3e
2024-03-14
2017
12
a558fd
2023-05-11
2017
8
075c19
2025-03-12
2019
7
bc05ec
2022-11-24
2015
4
b8e83a
2021-03-03
2015
8
f03c01
2025-09-08
2019
9
b1e777
2018-10-20
2015
8
050400
2021-05-13
2019
7
91476e
2024-02-05
2016
5
e96033
2024-01-11
2018
6
a8e3b5
2021-02-10
2015
5
03892b
2023-03-22
2017
6
66bc02
2025-03-07
2019
3
a62f1e
2018-11-22
2015
3
cb4045
2022-11-05
2016
11
a7dca6
2023-12-01
2018
6
c9b460
2022-10-24
2016
12
e824f3
2025-03-18
2019
4
4b1b0a
2025-01-07
2022
3
f43da9
2018-10-05
2016
12
36aa6d
2017-05-10
2016
12
cd7110
2026-01-10
2016
3
d1ad0f
2022-03-14
2016
6
3a3d9b
2022-12-21
2016
12
6c732f
2025-01-21
2019
5
ec1b05
2022-11-25
2019
11
58607a
2022-03-05
2017
6
402fc6
2023-03-21
2017
7
c5058d
2024-10-03
2019
5
fba9d1
2016-10-19
2015
2
e8e7d4
2022-07-12
2016
11
6e036b
2024-03-11
2018
7
1ea15d
2021-02-18
2015
2
e15eb1
2024-12-05
2016
1
ac1a25
2018-10-25
2016
10
749fd0
2020-10-19
2015
2
79bfa6
2024-12-20
2019
2
d51841
2022-01-21
2016
3
759149
2018-05-02
2016
5
87f284
2022-09-13
2017
1
d3b90d
Data Explorer
56.2 MB

corrosions_training.csv

environment_test.csv

environment_training.csv

Summary
3 files

76 columns


Download All