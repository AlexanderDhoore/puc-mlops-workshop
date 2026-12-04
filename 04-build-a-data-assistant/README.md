# 4 · Give your app a data assistant

**Can someone ask your dashboard a question in plain English?** In assignment 3 the LLM helped you write code. Here the person using your app talks to the LLM. The starter already has a chat interface and a working tool for **recorded pickups**. You will give it a second tool for **predicted pickups**, using the JFK model you served in assignment 2.

## Ask the working assistant

1. Keep the forecast dashboard running on port **8000**. If you stopped it, open a terminal in `02-serve-a-forecast` and run `docker compose up -d`. Check the **Forecast** button for JFK on **28 January at 22:00**. It should return **1,152.5**.
2. Open a second terminal at the root of your workshop checkout:

   ```bash
   cd 04-build-a-data-assistant
   docker compose up --build
   ```

3. Open **`http://10.26.50.N:8001/`** in your laptop browser, replacing `N` with your LXC number. Click **Send** on the prefilled question about JFK. Expect **1,049 recorded pickups**. Expand **lookup_pickups** below the answer. Which zone, day and hour did the model request? Which value came back from your app?

   ![The chat answer and expanded lookup_pickups result both show 1,049 recorded JFK pickups at 22:00 on 28 January 2024.](images/lookup-pickups-jfk.png)

4. Ask *“What did the model predict for JFK at that same hour?”* The starter has access to observations only. A predicted number is trustworthy here when the chat shows a successful call to the prediction tool you are about to add.

The chat runs alongside your existing dashboard. Its backend calls the forecast service over the Docker network as `http://app:8000`. It reads the workshop virtual key from a read-only mount. Your browser only calls the chat backend.

## Follow one tool call

![The model requests a lookup, the chat backend calls the forecast API, and the model receives the recorded count.](tool-call.svg)

Open [tools.py](tools.py). Each entry in `TOOLS` has **a description**, **an input schema** and **a Python function**. The first two tell the model when and how to ask for a tool. The function runs in your container.

Follow `lookup_pickups` from its registry entry to `call_api()`. Then look at [chat.py](chat.py). Find the line that calls `handler(args)` and the message with `"role": "tool"`. That message carries the result back to the LLM, paired with the ID of the call it requested. You can reuse this loop for a new tool by editing just **tools.py**.

## Add a prediction tool

**Start with the API contract.** Open Swagger at **`http://10.26.50.N:8000/docs`** and try **POST /predict** with:

```json
{"forecast_hour": "2024-01-28T22:00:00"}
```

The response includes `predicted_pickups`. The model behind this endpoint serves **JFK only**, for whole New York local hours from **22 to 28 January 2024**.

In **tools.py**, use the existing lookup as your pattern:

1. Define a Pydantic input class with one string field, `forecast_hour`. Describe the local timestamp and supported dates in `Field(description=...)`.
2. Write a handler that calls `call_api("/predict", {"forecast_hour": args.forecast_hour})` and returns the response. Passing a payload makes this helper send a JSON **POST**.
3. Add a `predict_jfk_pickups` entry to `TOOLS` with the description, your input class and your handler. Describe it as a **forecast for JFK** so the model can distinguish it from a historical lookup.

You can ask VS Code Chat: *“Read tools.py and the POST /predict contract. Walk me through adding a second tool. Keep the existing lookup and reuse the tool loop.”* Save **tools.py**. Uvicorn reloads the file automatically.

## Check the result

Refresh the chat page to start a fresh conversation. Ask:

> For JFK on 28 January 2024 at 22:00, how many pickups were recorded and how many did the model predict?

Expand the tool calls. The wording and call order can vary. Check the two results against the dashboard:

| Tool | Result |
| --- | ---: |
| `lookup_pickups` | 1,049 recorded |
| `predict_jfk_pickups` | 1,152.5 predicted |

The forecast exceeded the observation by **103.5 pickups**. If the answer looks right but one tool is missing, try asking for that value alone in a fresh chat. If a tool reports HTTP 501, check the forecast function from assignment 2. If the page reports an inference error, check the Compose terminal and retry your question.

**Try it yourself.** Ask for a LaGuardia observation and a LaGuardia forecast. Does the assistant distinguish the zones supported by each tool?
