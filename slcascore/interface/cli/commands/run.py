import typer
from pathlib import Path
from slcascore.api_core.run import run_from_config
from slcascore.interface.reporting.summary import build_summary
from slcascore.interface.reporting.pdf import generate_pdf_report

app = typer.Typer(help="SL-CAS: System Load & Cascade Analysis Suite")

@app.command()
def run(config: Path, data: Path, output: Path = Path("output")):
    """
    Run a full SL-CAS diagnostic using a config file + data source.
    """

    typer.echo(f"[+] Loading config: {config}")
    typer.echo(f"[+] Loading data:   {data}")

    result = run_from_config(config_path=config, data_path=data)

    typer.echo("[+] Simulation complete.")
    output.mkdir(parents=True, exist_ok=True)

    summary = build_summary(result)
    summary_path = output / "summary.json"
    summary_path.write_text(summary.json(indent=2))

    typer.echo(f"[+] Written summary to: {summary_path}")

    pdf_path = output / "diagnostic_report.pdf"
    generate_pdf_report(result, pdf_path)

    typer.echo(f"[+] Report generated: {pdf_path}")


@app.command()
def simulate(config: Path, steps: int = 50):
    """
    Run a forward simulation using the engine dynamics.
    """
    typer.echo(f"[+] Running simulation for {steps} steps...")

    result = run_from_config(config_path=config, simulate_only=True, steps=steps)

    typer.echo("[+] Simulation path complete.")
    typer.echo(result.to_json())


@app.command()
def validate(config: Path):
    """
    Validate ontology + metric schema + config structure.
    """

    from slcascore.ontology.validation import validate_ontology
    from slcascore.config.loader import load_run_config

    cfg = load_run_config(config)
    errors = validate_ontology(cfg.ontology)

    if errors:
        typer.echo("[!] Validation issues detected:")
        for e in errors:
            typer.echo(f"   - {e}")
    else:
        typer.echo("[+] Ontology + config validated cleanly.")


if __name__ == "__main__":
    app()
