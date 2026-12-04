# 3 · Extend the app with VS Code Chat

You have a working chart of recorded pickups. Was Sunday evening at JFK busier than **the same hour a week earlier**? Work with a coding assistant to add that comparison to the app you built in assignment 2.

## Connect VS Code Chat to Flash Next

Use the same **Remote SSH** window and workshop folder as before. Your instructor has placed the workshop virtual key in `/root/qwen-key.txt` on your LXC. The key already grants access to the workshop model.

1. In the remote window, choose **File → Open File…**, enter `/root/qwen-key.txt`, copy the key and close that tab. Paste it only into the credential prompt in step 3. Keep it out of Chat and the repository.
2. Open **Chat**, open the model picker and use the settings icon under **Other Models** to open **Language Models**. Select **Add Models → Custom Endpoint**.

   ![Open Language Models from the VS Code Chat model picker](images/vscode-open-language-models.png)

   ![Choose Custom Endpoint in Add Models](images/vscode-custom-endpoint.png)

3. Name the endpoint **VIVES Cluster**, enter the virtual key at the prompt and choose **Chat Completions** for the API type.

   ![Select Chat Completions as the API type](images/vscode-api-type.png)

4. VS Code opens `chatLanguageModels.json`. Find the new **VIVES Cluster** entry and keep its generated `apiKey` reference. Set its `apiType` to `chat-completions`. Replace **only its models array** with the array below. Save the file.

```json
[
  {
    "id": "qwen3.8-flash-next",
    "name": "Qwen3.8 Flash Next",
    "url": "https://api.llm.mechatronics.be/v1/chat/completions",
    "apiType": "chat-completions",
    "toolCalling": true,
    "vision": true,
    "contextWindow": 131072,
    "maxOutputTokens": 32768,
    "thinking": true,
    "supportsReasoningEffort": ["low", "medium", "xhigh"],
    "reasoningEffortFormat": "chat-completions",
    "streaming": true
  }
]
```

5. In Chat, select **Qwen3.8 Flash Next** and **Agent** mode. Start with **low** reasoning effort if the picker offers it. Try one small read-only task:

   > Read `02-serve-a-forecast/compose.yaml`. Which port does Docker publish on my LXC? What dashboard URL would someone on machine 7 open in their laptop browser? Point me to the line that tells you. Leave the files as they are.

Look for the assistant reading the file and explaining the port mapping. The model runs on the VIVES inference server. VS Code supplies the tools that read and edit the workspace on your LXC.

![VS Code Chat identifies port 8000 and cites the 8000:8000 mapping on line 7 of compose.yaml.](images/vscode-chat-compose-port.png)

![VS Code Chat sends context to the model and runs workspace tools on the LXC](images/chat-workspace.svg)

## Add last week to the chart

**First, ask for a plan.** Find out how the existing app works before asking for edits.

> Trace the Recorded pickups chart from the Vue component to the FastAPI route and the Parquet data. How could we compare each hour with the same local hour seven days earlier? Suggest the smallest change and wait before editing.

Once you have reviewed the plan, open **Default permissions** below the Chat input and choose **Autopilot (Preview)** for this workshop chat. This lets the agent edit files and run commands for the chart change with fewer approval prompts. You can review the diff when it finishes.

![VS Code Chat permissions picker with Autopilot (Preview) highlighted](images/vscode-autopilot.png)

**Then ask for one change.** Keep the existing bars and add a clearly labelled line for the previous week. The two series should follow the selected date and zone. Ask what the chart should display when the previous week falls outside the available data. Preserve the JFK forecast and review the proposed diff.

![VS Code Chat editing the Vue chart and its legend](images/chat-frontend-edits.png)

**Check the chart.** Open the dashboard at `http://10.26.50.N:8000/` on your LXC and select **JFK Airport, 28 January 2024**. Each bar shows that day's pickups. The comparison line shows the same hour on 21 January. Switch to LaGuardia to check that both series follow the zone. Select 1 January to see how the app handles a missing previous week.

![Recorded hourly pickups in teal and the previous Sunday as a dashed orange line](images/weekly-comparison.png)

**Check the numbers.** In Swagger UI at `http://10.26.50.N:8000/docs`, run **GET /history** with zone `132` and day `2024-01-28`. Find hour `22`: expect **1,049 pickups** on 28 January and **1,036** on 21 January. The chart tooltip may show only the current count. If the API returns both counts but the browser shows only bars, hard-refresh with **Ctrl+Shift+R**. If the counts differ, give the assistant the expected and observed values and ask it to trace the difference.

For an optional extension, ask the assistant to show the busiest hour for each of the two days. Decide how you want the dashboard to communicate a tie.

## Try the same assistant in a terminal

If VS Code Chat setup gets in the way, open a remote terminal **in the workshop repository** and run:

```bash
pi --provider vives --model qwen3.8-flash-next
```

The workshop setup reads your virtual key from the private file on the LXC. Start with the same read-only port question. You can continue the exercise in Pi, or compare the way the two tools show a file read and a proposed edit. Use one tool at a time for edits to the same files. Exit Pi with **Ctrl+C** twice.
