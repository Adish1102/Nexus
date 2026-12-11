// Tabular Editor 2 CLI script — Gate B for PBIP semantic models
// Usage: TabularEditor.exe "<proj>\*.SemanticModel\definition" -S te-check.cs -A
var errors = 0;
var tableCount = Model.Tables.Count();
var measureCount = Model.AllMeasures.Count();
Info("Tables=" + tableCount);
Info("Measures=" + measureCount);
foreach (var t in Model.Tables) {
    Info("Table " + t.Name + " cols=" + t.Columns.Count() + " measures=" + t.Measures.Count());
}
foreach (var m in Model.AllMeasures) {
    var expr = m.Expression ?? "";
    if (string.IsNullOrWhiteSpace(expr)) {
        Error("Empty expression: " + m.Name);
        errors++;
    } else {
        Info("Measure OK: " + m.DaxObjectFullName + " len=" + expr.Length.ToString());
    }
    try {
        var deps = m.DependsOn.Deep().OfType<Measure>().Select(x => x.Name).Distinct().ToList();
        Info("  deps: " + string.Join(", ", deps.ToArray()));
        if (deps.Any(d => d.Equals(m.Name, StringComparison.OrdinalIgnoreCase))) {
            Error("CYCLE involving " + m.Name);
            errors++;
        }
    } catch (Exception ex) {
        Warning("Deps " + m.Name + ": " + ex.Message);
    }
}
var groups = Model.AllMeasures.GroupBy(m => m.Name.ToLowerInvariant()).Where(g => g.Count() > 1).ToList();
foreach (var g in groups) {
    Error("Duplicate measure name (case-insensitive): " + g.Key);
    errors++;
}
Info("TOTAL_ERRORS=" + errors.ToString());
if (errors > 0) Error("FAILED");
else Info("PASSED");
