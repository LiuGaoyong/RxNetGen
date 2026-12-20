import json
import pathlib
from typing import Annotated

import pandas as pd
import typer
from ase import Atoms
from ase.visualize import view as _ase_view

from graphatoms.system import SysGraph
from rxnetgen.network import ReactionNetwork as Net

__p_help__ = "Path to the network directory."
Path = Annotated[str, typer.Option("--path", "-p", help=__p_help__)]
pd.set_option("display.max_colwidth", None)  # don't truncate cell contents
pd.set_option("display.max_columns", None)  # show all columns
pd.set_option("display.max_rows", None)  # show all rows
pd.set_option("display.width", None)  # don't wrap lines


def _detect_db_format(path: str | pathlib.Path, default: str = "dir") -> str:
    """Detect stored ``db_format`` from metadata or database files on disk."""
    p = pathlib.Path(path)
    meta_file = p / "metadata-basic.json"
    if meta_file.is_file():
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            fmt = str(data.get("db_format", "")).strip().lower()
            if fmt and fmt != "dir":
                return fmt
        except Exception:
            pass
    if any(p.glob("*.h5")) or any(p.glob("*.hdf5")):
        return "h5"
    if any(p.glob("*.sqlite")) or any(p.glob("*.db")):
        return "sqlite"
    return default


def _open_network(path: str | pathlib.Path, fmt: str | None = None) -> Net:
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Network directory {p} does not exist.")
    eff_fmt = fmt if fmt is not None else _detect_db_format(p)
    return Net(p, restart=True, format=eff_fmt)


# --------------
# Main command
# --------------
main = typer.Typer(no_args_is_help=True)


@main.command()
def summary(path: Path = ".") -> None:
    with _open_network(path) as net:
        print(net.summary())


@main.command(no_args_is_help=True)
def merge(
    args: Annotated[
        list[str],
        typer.Argument(
            help=f"{Net.__name__} directories to merge (one or more)"
        ),
    ],
    path: Path = "./event",
    db_format: Annotated[
        str | None,
        typer.Option(
            "--db-format",
            "-f",
            help="Target database format (dir, h5, sqlite).",
        ),
    ] = None,
) -> None:
    lst = [_open_network(p) for p in args]
    try:
        target_fmt = (
            db_format
            if db_format is not None
            else (lst[0].metadata.basic.db_format if lst else "dir")
        )
        if target_fmt not in (
            "dir",
            "directory",
            "folder",
            "h5",
            "hdf5",
            "sqlite",
        ):
            raise ValueError(f"Unsupported db_format: {target_fmt!r}")
        merged = Net.merge(*lst, new_path=path, new_format=target_fmt)
        merged.close()
    finally:
        for net in lst:
            net.close()


# ----------------
# Table subcommand
# ----------------
show = typer.Typer(no_args_is_help=True)
main.add_typer(show, name="show")


@show.command(name="reaction")
def show_reaction(arg: str, path: Path = ".") -> tuple[int, Net]:
    net = _open_network(path)
    df = net.metadata.table.dataframe
    try:
        i = int(arg)
    except ValueError:
        i = net.metadata.table.key_rxn.index(arg)
    print(df.iloc[i])
    return i, net


@show.command()
def table(path: Path = ".") -> None:
    with _open_network(path) as net:
        df = net.metadata.table.dataframe
        cols = [
            "key_rxn",
            "Ea_forword",
            "rate_forword",
            "rate_reversed",
            "Ea_reversed",
            "count",
            "dE",
        ]
        print(df[cols])


# ----------------
# View subcommand
# ----------------
view = typer.Typer(no_args_is_help=True)

main.add_typer(view, name="view")


@view.command(name="reaction")
def view_reaction(
    name: str,
    path: Path = ".",
    forward: bool = True,
) -> None:
    idx, net = show_reaction(name, path)
    key_rxn = net.metadata.table.key_rxn[idx]
    _, rxn = net.read_event(key_rxn)
    if not forward:
        rxn = rxn.reversed
    return rxn.view()


@view.command(name="structure")
def view_structure(
    name_or_path: str,
    path: Path = ".",
) -> None:
    fname = pathlib.Path(name_or_path)
    if fname.name.count("*") == 0:
        if fname.exists() and fname.is_file():
            return _ase_view(SysGraph.read_npz(fname).to_ase())
    else:
        matched_files = sorted(fname.parent.glob(fname.name))
        if matched_files:
            return _ase_view(
                [SysGraph.read_npz(i).to_ase() for i in matched_files]
            )
    name = name_or_path
    atoms: Atoms | None = None
    with _open_network(path) as net:
        for type in ("gas", "ts", "minima", "cluster", "system"):
            if net.contain_sysgraph(name, type=type):
                atoms = net.read_atoms(name, type=type)
                break
    if atoms is None:
        raise ValueError(f"structure {name} is not in the database.")
    return _ase_view(atoms)


if __name__ == "__main__":
    main()
