# 2 · Turn the notebook into a web app

A colleague wants to check pickup demand at JFK without opening a notebook. In this assignment you’ll start a **Vue.js dashboard** with a **FastAPI backend**, then connect the trained decision tree to its forecast button. You’ll make one small Python change by hand.

![The dashboard and Swagger UI use the same two FastAPI routes. History reads Parquet and prediction calls the trained JFK tree.](images/forecast-request.svg)

## 1 · Start the dashboard

In the VS Code **Remote SSH** window, open a terminal at the workshop repository root on your LXC and run:

```bash
cd 02-serve-a-forecast
docker compose up --build
```

The first build can take a few minutes. Leave the terminal running once Uvicorn reports **Application startup complete**.

On the workshop network, open **`http://10.26.50.N:8000/`** in your laptop browser. Replace `N` with your assigned machine number, the same last number you use for SSH. For example, machine 7 uses `http://10.26.50.7:8000/`. Docker publishes port 8000 on your LXC. FastAPI serves both the Vue frontend and the API. The container reads the prepared dataset from the LXC through a read-only mount.

![The running dashboard with the recorded pickups chart and the JFK forecast form](images/taxi-forecast.png)

## 2 · Check what already works

The chart starts at **JFK Airport on 28 January 2024**. Its busiest hour should be **22:00**, with **1,049 recorded pickups**. Switch to LaGuardia or choose another January day. When the bars change, you’ve checked the whole path from the browser through FastAPI and DuckDB to `hours.parquet`.

Now click **Forecast** with the default inputs. You should see **Forecast not implemented yet**. History and prediction are separate routes. Only the forecast is waiting for your change.

![JFK forecast for 28 January at 22:00 showing Forecast not implemented yet.](images/forecast-starter.png)

## 3 · Bring one function across

1. Open the [assignment 1 notebook](../01-explore-trips/01-explore-trips.ipynb) and find **4 · Can a tree forecast that peak?**
2. In the cell starting with `from sklearn.tree import DecisionTreeRegressor`, copy **only the complete `calendar_features(hours)` function**, from its `def` line through its indented `return`.
3. Open [backend/forecast.py](backend/forecast.py). Under the `TODO`, replace the three-line placeholder function with your copy. Save the file.

The notebook trained the tree on **hour of day** and **day of week**. The API already loads that trained JFK tree. Your function gives it the same two columns, in the same order, when someone sends a timestamp. The container sees your edit through its backend bind mount. Uvicorn reloads automatically.

## 4 · Check the API, then the app

In your browser, visit **`http://10.26.50.N:8000/docs`** using your own machine number, or click **API documentation** in the dashboard header. Expand **POST /predict**, select **Try it out**, and execute the example request:

```json
{"forecast_hour": "2024-01-28T22:00:00"}
```

Look for **200** and `"predicted_pickups": 1152.5` in the response. The tree predicts an average, so a fractional value is expected. If you still see **501**, check that you saved the Python file in the remote workspace and that Uvicorn has finished reloading.

![Swagger UI showing the JFK forecast request and successful JSON response](images/swagger-ui-demo.png)

Return to the dashboard and click **Forecast** again. The same **1,152.5 predicted pickups** should appear. Compare this with the **1,049 recorded pickups** on the chart. The history selector covers three zones. The forecast stays at JFK because that is where the tree was trained.

![JFK dashboard showing 1,152.5 predicted pickups for 28 January 2024 at 22:00.](images/forecast-result.png)

When you’re finished, press **Ctrl+C** in the Compose terminal. You can start the app again with `docker compose up`. Your Python edit stays in the assignment folder.
