const { createApp } = Vue;

async function request(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "Check the selected date and hour.");
  }
  return body;
}

createApp({
  data() {
    return {
      zones: [{ id: 132, name: "JFK Airport" }, { id: 138, name: "LaGuardia Airport" }, { id: 161, name: "Midtown Center" }],
      zone: 132, day: "2024-01-28", rows: [], historyError: "", historySequence: 0,
      forecastDay: "2024-01-28", hour: 22, busy: false, result: ""
    };
  },
  computed: {
    peak() { return this.rows.reduce((best, row) => row.pickups > best.pickups ? row : best, this.rows[0]); },
    scale() { return Math.max(1, this.peak.pickups); }
  },
  methods: {
    label(hour) { return String(hour).padStart(2, "0") + ":00"; },
    async loadHistory() {
      const sequence = ++this.historySequence;
      this.historyError = "";
      try {
        const rows = await request("/history?" + new URLSearchParams({ zone: this.zone, day: this.day }));
        if (sequence === this.historySequence) this.rows = rows;
      } catch (error) {
        if (sequence === this.historySequence) { this.rows = []; this.historyError = error.message; }
      }
    },
    async forecast() {
      const timestamp = this.forecastDay + "T" + this.label(this.hour) + ":00";
      this.busy = true;
      try {
        const data = await request("/predict", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ forecast_hour: timestamp })
        });
        this.result = data.predicted_pickups.toLocaleString("en-US") + " predicted pickups at JFK · " + timestamp.replace("T", " ");
      } catch (error) { this.result = error.message; }
      finally { this.busy = false; }
    }
  },
  mounted() { this.loadHistory(); }
}).mount("#app");
