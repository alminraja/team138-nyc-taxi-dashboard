NYC Taxi Demand Explorer
CSE 6242 Data and Visual Analytics, Team 138
Almin Raja, Gustavo Narez Medina, Aiman Mobhani, Shu Liu, Brian Joseph Federle


1. WHAT THIS IS

An interactive dashboard that predicts and visualizes hourly yellow taxi pickups
for each of the 263 NYC TLC taxi zones, using the public 2025 TLC trip records.

Four models were trained on January-September 2025 and tested on
October-December 2025: a historical-average baseline, Ridge regression,
Random Forest and XGBoost. The dashboard shows the October-December test
period, where predictions can be compared with actual demand.


2. FILES

app.py                   The dashboard (Streamlit + Plotly).
requirements.txt         Python packages needed to run the dashboard.
taxi_zones.geojson       TLC taxi zone boundaries (263 zones).
hourly_demand.csv        Actual pickups per zone and hour for all of 2025
                         (about 2.3 million rows: zone_id, date, hour, actual_demand).
model_predictions.csv    October-December 2025 test period: actual demand, the
                         four models' predictions, the typical demand for that
                         zone, weekday and hour, and a high/normal/low flag.
zone_volatility.csv      Per-zone mean, standard deviation, maximum and
                         volatility of hourly pickups.
.streamlit/config.toml   Optional. Sets the dashboard font.

All data files must be in the same folder as app.py.


3. HOW TO RUN

Requires Python 3.9 or newer. The dashboard was tested with Streamlit 1.50,
Plotly 7.1 and pandas 2.3.

Step 1. Open a terminal and go to the folder that contains app.py:
        cd path/to/folder

Step 2. Install the packages:
        pip3 install -r requirements.txt

Step 3. Start the dashboard:
        python3 -m streamlit run app.py

Your browser opens the dashboard. The first load takes a few seconds because it
reads about 100 MB of data. After that, interactions are fast.

If the browser does not open, go to http://localhost:8501.
Press Ctrl+C in the terminal to stop the dashboard.


4. HOW TO USE THE DASHBOARD

- Date, Hour of day and Model: choose the moment and the model to show. Dates
  are limited to October 1 - December 31, 2025, the period the models did not
  train on.
- Map shows:
    Predicted demand           Pickups the selected model predicts for each zone.
    Actual demand              Pickups that actually happened.
    Unusual expected demand    How far the prediction is from the zone's typical
                               demand for that weekday and hour, in standard
                               deviations. Red is busier than normal, blue is
                               quieter. Zones that typically have fewer than 5
                               pickups in that hour are left blank.
- Hover over a zone for its actual, predicted and typical demand and the
  Random Forest high/normal/low flag.
- Click a zone on the map, or use the Zone dropdown, to open Zone detail:
  average pickups per hour, busiest hour, maximum hourly pickups and volatility
  for 2025, a line chart of actual vs. predicted pickups over a chosen date
  range, and an accuracy table.
- The accuracy table gives MAE and RMSE for each model, for the selected zone
  and for all zones, over the chosen date range.
- "Top 10 zones for this date and hour" lists the busiest (or most unusual) zones.


5. NOTES

- Zones 57, 104 and 105 have no shape in the TLC boundary file, so they do not
  appear on the map. Together they account for about 1,000 pickups in 2025.
- Data covers yellow taxis only, not app-based for-hire vehicles.
- The dashboard reads the CSV files; it does not train models. The files were
  produced by the team's data preprocessing (Gustavo), feature engineering and
  baseline (Shu) and model training (Aiman) steps.


6. TROUBLESHOOTING

- "pip3: command not found": use pip instead of pip3, or python3 -m pip.
- "FileNotFoundError": a data file is missing or not in the same folder as
  app.py. Check the file list in section 2.
- Click-to-select does not work or an error mentions on_select: upgrade
  Streamlit with pip3 install -U streamlit (version 1.35 or newer is required).
- The page looks dim for a few seconds after a change: it is recalculating.


7. DATA SOURCE

NYC Taxi and Limousine Commission (TLC) Trip Record Data, yellow taxi trips,
2025, and TLC taxi zone boundaries. Public data:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
