# 1 · Explore NYC pickups in a notebook

**When is JFK Airport busiest?** Explore a year of New York City rides and find out how demand changes over the course of a day. The workshop uses the 2024 **High Volume For-Hire Vehicle** trip records. Imagine booking a ride from JFK to your hotel through Uber or Lyft. That journey becomes **one row** with a pickup, a drop-off and a fare. The twelve monthly Parquet files are already on your workshop machine. [NYC TLC dataset and trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Guide to the columns (PDF)](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)

Each trip has a **pickup zone** and a **drop-off zone**. The IDs refer to areas of the city. Together with the timestamps, distance, duration and fares, they tell us where and when people travelled and what the ride cost. The records contain no street-by-street GPS trace.

![NYC taxi zones shaded by January 2024 pickups, with Midtown Center, LaGuardia and JFK marked.](images/nyc-pickup-zones.svg)

Darker zones recorded more pickups in January 2024. The three markers locate the areas you can compare later in the notebook. The colours show total rides per zone, regardless of its area.

## Open the notebook and select the kernel

1. Connect to your assigned LXC with **VS Code Remote SSH**. Check the SSH indicator in the lower-left corner. Use **File → Open Folder** and open `/root/puc-mlops-workshop`.
2. In the Explorer, expand **01-explore-trips** and open **01-explore-trips.ipynb**. You should see the heading *When is JFK busiest?*
3. Click the **▶** beside the first code cell. If VS Code asks for a kernel, select **MLOps workshop (Python 3.12)**. You can also use **Select Kernel** at the top right. If VS Code opens **Select a Python Environment**, choose **.venv (3.12.16)**. Its path ends in `puc-mlops-workshop/.venv/bin/python`.

![VS Code environment picker with the workshop .venv (3.12.16) highlighted in blue](images/select-python-environment.png)

The **kernel** is the Python process that runs your cells and remembers their variables. The workshop environment and packages are prepared on the LXC. The first cell should display **twelve monthly Parquet files** and their sizes. That is your first check that Python can see the workshop data.

## Follow the notebook

Run the cells in order with **Shift+Enter**. The [notebook](01-explore-trips.ipynb) guides you from reading one trip record to counting pickups with DuckDB and trying a first forecast. In the final panel, switch from JFK to LaGuardia and see how the busiest hour changes. Finish by choosing a month on the interactive city map. Zoom in and hover over a zone to read its pickup count.
