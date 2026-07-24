import typer
from slcascore.interface.cli.commands.run import run_command

app = typer.Typer(help="SL-CAS Operator CLI")

@app.callback(invoke_without_command=True)
def app_callback():
    """
    Root CLI callback.
    """
    pass

app.command("run")(run_command)

def main():
    app()

#remember to update someday and create better data extraction systems
