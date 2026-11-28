"""Zentraler Einstieg fuer Vorbereitung, Intervalllernen und Auftraege."""

from __future__ import annotations

import argparse
from pathlib import Path

from nvb import (
    BenchmarkConfig,
    BrainConfig,
    ConversationEngine,
    DynamicTaskSolver,
    ExperienceAgent,
    ExperienceConfig,
    MiniGridUnavailable,
    MiniGridBenchmark,
    NVBBrain,
    SolutionEvaluator,
    TaskLearner,
    TextTestConfig,
    TextTrainConfig,
    TextWorldTester,
    TextWorldTrainer,
    make_minigrid_environment,
    tokenize,
)
from nvb.material import MaterialArchive, MaterialKind, append_material, prepare_archive
from nvb.paging import NeuralPageStore
from nvb.training import StreamTrainer, TrainingState
from nvb.study import (
    MiniGridStudyTester,
    MiniGridStudyTrainer,
    StudyTestConfig,
    StudyTrainConfig,
)


def _prepare(args: argparse.Namespace) -> None:
    count = prepare_archive(args.source, args.archive, overwrite=args.force)
    print(f"Materialkapseln: {count}")
    print(f"Archiv: {args.archive.resolve()}")


def _train(args: argparse.Namespace) -> None:
    archive = MaterialArchive(args.archive)
    if args.state.exists():
        brain = NVBBrain.load(args.state)
        origin = "fortgesetzt"
    else:
        brain = NVBBrain(
            BrainConfig(
                seed=42,
                max_neurons=4096,
                max_connections_per_neuron=48,
                neurogenesis_threshold=1.2,
            )
        )
        origin = "neu erzeugt"
    state = TrainingState.load(args.cursor) if args.cursor.exists() else TrainingState()
    pages = NeuralPageStore(args.pages, archive.fingerprint)
    trainer = StreamTrainer(brain, archive, state, pages)
    report = trainer.run_interval(
        sequential_limit=args.units,
        recall_limit=args.recall,
    )
    trainer.save(args.state, args.cursor)

    print(f"NVB-Zustand: {origin}")
    print(f"Intervall: {report.interval}")
    print(f"Archivposition: {report.cursor}/{report.archive_units}")
    print(f"Neue Materialkapseln: {report.sequential_units}")
    print(f"Bedarfsabrufe: {report.recalled_units}")
    print(f"Neue Neuronen: {report.new_neurons}")
    print(f"Neue Verbindungen: {report.new_connections}")
    print(f"Lokale Neuigkeit: {report.local_novelty:.6f}")
    print(f"Wissensruf: {report.knowledge_query or '-'}")
    print(f"Archivende erreicht: {'ja' if report.exhausted else 'nein'}")
    print(f"Ausgelagerte Auftragsneuronen: {report.paged_episodes}")
    print(f"Aktive Auftragsneuronen: {report.active_task_episodes}")


def _ask(args: argparse.Namespace) -> None:
    brain = NVBBrain.load(args.state)
    archive = MaterialArchive(args.archive)
    pages = NeuralPageStore(args.pages, archive.fingerprint)
    pages.consolidate_active(brain, archive)
    result = DynamicTaskSolver(
        brain, archive, max_thoughts=args.thoughts, page_store=pages
    ).solve(args.request)
    # Auch das Bearbeiten eines Auftrags ist eine fortgesetzte Aktivitaet.
    brain.save(args.state)
    print(f"Antwort: {result.answer if result.answer is not None else '[noch unbekannt]'}")
    print(f"Vertrauen: {result.confidence:.3f}")
    print(f"Begründung: {result.reason}")
    print(f"Gedankenraum: {len(result.thoughts)}/{args.thoughts}")
    for thought in result.thoughts:
        print(
            f"  #{thought.unit_id} {thought.total_score:.3f} | "
            f"{thought.request} -> {thought.answer}"
        )
    for index, step in enumerate(result.steps, start=1):
        print(
            f"  Schritt {index}: {step.request} -> "
            f"{step.answer if step.answer is not None else '[noch unbekannt]'} "
            f"({step.confidence:.3f})"
        )


def _teach(args: argparse.Namespace) -> None:
    archive_before = MaterialArchive(args.archive)
    unit = append_material(
        args.archive,
        MaterialKind.TASK,
        args.request,
        args.answer,
    )
    archive = MaterialArchive(args.archive)
    if archive.fingerprint != archive_before.fingerprint:
        raise RuntimeError("Archividentität wurde beim Erweitern unerwartet verändert")
    brain = NVBBrain.load(args.state)
    pages = NeuralPageStore(args.pages, archive.fingerprint)
    pages.consolidate_active(brain, archive)
    TaskLearner(brain, archive.fingerprint, pages).observe(unit)
    brain.save(args.state)
    print(f"Neue Erfahrung: #{unit.unit_id}")
    print(f"Auftrag: {unit.text}")
    print(f"Ergebnis: {unit.expected}")
    print(f"Ausgelagerte Auftragsneuronen: {pages.page_count}")


def _judge(args: argparse.Namespace) -> None:
    brain = NVBBrain.load(args.state)
    archive = MaterialArchive(args.archive)
    pages = NeuralPageStore(args.pages, archive.fingerprint)
    pages.consolidate_active(brain, archive)
    result = DynamicTaskSolver(
        brain, archive, max_thoughts=args.thoughts, page_store=pages
    ).solve(args.request)
    proposed = result.answer
    successful = proposed is not None and tokenize(proposed) == tokenize(args.correct)
    evaluator = SolutionEvaluator(brain, pages)
    reliability: float | None = None
    path_name = "kein vorhandener Pfad"
    if result.procedure_id is not None:
        reliability = evaluator.record_path(result.procedure_id, successful)
        path_name = result.procedure_id
    elif result.thoughts:
        unit_id = result.thoughts[0].unit_id
        reliability = evaluator.record_episode(unit_id, successful)
        path_name = f"Auftragsepisode #{unit_id}"

    learned_unit = None
    if not successful:
        learned_unit = append_material(
            args.archive,
            MaterialKind.TASK,
            args.request,
            args.correct,
        )
        archive = MaterialArchive(args.archive)
        TaskLearner(brain, archive.fingerprint, pages).observe(learned_unit)
    brain.save(args.state)
    print(f"Vorgeschlagen: {proposed if proposed is not None else '[unbekannt]'}")
    print(f"Beobachtetes Ergebnis: {args.correct}")
    print(f"Bewertung: {'Erfolg' if successful else 'Fehlschlag'}")
    print(f"Bewerteter Pfad: {path_name}")
    if reliability is not None:
        print(f"Lokale Pfadzuverlaessigkeit: {reliability:.3f}")
    if learned_unit is not None:
        print(f"Korrekturerfahrung gelernt: #{learned_unit.unit_id}")


def _chat(args: argparse.Namespace) -> None:
    brain = NVBBrain.load(args.state)
    archive = MaterialArchive(args.archive)
    pages = NeuralPageStore(args.pages, archive.fingerprint)
    engine = ConversationEngine(
        brain,
        args.archive,
        pages,
        max_thoughts=args.thoughts,
    )
    print("NVB-Gespräch gestartet.")
    print("/status zeigt den Zustand, /help die Kurzbefehle, /exit beendet.")
    while True:
        try:
            utterance = input("Du> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        command = utterance.strip().casefold()
        if command in {"/exit", "/quit", "/ende"}:
            break
        if command == "/status":
            print(f"NVB> {engine.status()}")
            continue
        if command == "/help":
            print(
                "NVB> Stelle eine Aufgabe, schreibe eine Aussage oder bewerte "
                "die letzte Antwort mit 'richtig'/'falsch'. Nach 'falsch' folgt "
                "die richtige Antwort. Direktes Lehren: "
                "lerne: Auftrag => Antwort"
            )
            continue
        turn = engine.process(utterance)
        brain.save(args.state)
        print(f"NVB> {turn.response}")
        if turn.intent in {"task", "task_unknown"}:
            print(f"     Vertrauen: {turn.confidence:.3f}")
    brain.save(args.state)
    print("NVB-Gespräch gespeichert und beendet.")


def _ui(args: argparse.Namespace) -> None:
    # Tkinter wird nur für diesen Befehl geladen. Training und Konsolenbetrieb
    # bleiben dadurch vollständig unabhängig von einer grafischen Oberfläche.
    from nvb.inspector import launch_inspector

    launch_inspector(args.state, args.archive, args.pages)


def _minigrid(args: argparse.Namespace) -> None:
    """Trainiert den eigenen NVB-Zyklus an einer optionalen MiniGrid-Welt."""

    if args.state.exists():
        brain = NVBBrain.load(args.state)
        origin = "fortgesetzt"
    else:
        brain = NVBBrain(
            BrainConfig(
                seed=args.seed,
                structural_interval=0,
                max_neurons=120000,
                max_connections_per_neuron=256,
                enable_neurogenesis=False,
            )
        )
        origin = "neu erzeugt"
    agent = ExperienceAgent(
        brain,
        ExperienceConfig(
            curiosity=args.curiosity,
            recall_limit=args.recall,
            temporal_horizon=args.horizon,
            max_path_neurons=args.max_paths,
            novelty_drive=args.novelty,
        ),
    )
    try:
        environment = make_minigrid_environment(
            args.environment,
            seed=args.seed,
            render=args.render,
            living_cost=args.living_cost,
            actions=(
                tuple(part.strip() for part in args.actions.split(",") if part.strip())
                if args.actions
                else None
            ),
            render_delay=args.render_delay if args.render else 0.0,
            vary_seed=args.vary_seed,
        )
    except MiniGridUnavailable as error:
        raise SystemExit(str(error)) from error

    try:
        baseline = [
            agent.run_episode(
                environment,
                max_steps=args.steps,
                explore=False,
                learn=False,
            )
            for _ in range(args.evaluations)
        ]
        training = [
            agent.run_episode(
                environment,
                max_steps=args.steps,
                explore=True,
                learn=True,
            )
            for _ in range(args.episodes)
        ]
        evaluation = [
            agent.run_episode(
                environment,
                max_steps=args.steps,
                explore=False,
                learn=False,
            )
            for _ in range(args.evaluations)
        ]
    finally:
        environment.close()
    brain.save(args.state)

    def successes(reports) -> int:
        return sum(report.completed and report.total_reward > 0.0 for report in reports)

    def mean_reward(reports) -> float:
        return (
            sum(report.total_reward for report in reports) / len(reports)
            if reports
            else 0.0
        )

    def mean_success_steps(reports) -> float | None:
        values = [
            report.steps
            for report in reports
            if report.completed and report.total_reward > 0.0
        ]
        return sum(values) / len(values) if values else None

    paths = sum(
        "experience_path" in neuron.labels for neuron in brain.neurons.values()
    )
    experienced = sum(
        neuron.state.experience_count
        for neuron in brain.neurons.values()
        if "experience_path" in neuron.labels
    )
    first_window = training[: min(20, len(training))]
    last_window = training[-min(20, len(training)) :] if training else []
    print(f"NVB-Zustand: {origin}")
    print(f"MiniGrid-Umgebung: {args.environment}")
    print(
        f"Erfolg vor Lernen: {successes(baseline)}/{len(baseline)}"
    )
    print(f"Trainingsfolgen: {len(training)}")
    print(
        f"Erfolg erste Phase: {successes(first_window)}/{len(first_window)}"
    )
    print(
        f"Erfolg letzte Phase: {successes(last_window)}/{len(last_window)}"
    )
    print(
        f"Erfolg nach Lernen: {successes(evaluation)}/{len(evaluation)}"
    )
    print(f"Mittlere Belohnung vorher: {mean_reward(baseline):.6f}")
    print(f"Mittlere Belohnung nachher: {mean_reward(evaluation):.6f}")
    success_steps = mean_success_steps(evaluation)
    print(
        "Mittlere Zielschritte nachher: "
        + (f"{success_steps:.2f}" if success_steps is not None else "kein Erfolg")
    )
    print(f"Erlernte Handlungspfade: {paths}")
    print(f"Verdichtete Pfaderfahrungen: {experienced}")
    print(f"Neuronen: {len(brain.neurons)}")
    print(f"Verbindungen: {len(brain.connections)}")
    print(f"Datei: {args.state.resolve()}")


def _benchmark(args: argparse.Namespace) -> None:
    log_path = args.log or args.state.with_suffix(".nvblog")
    benchmark = MiniGridBenchmark(
        args.state,
        log_path,
        BenchmarkConfig(
            suite_id=args.suite,
            training_episodes=args.episodes,
            evaluation_episodes=args.evaluations,
            until_mastered=args.until_mastered,
            seed=args.seed,
            render=args.render and not args.speed_mode,
            render_delay=0.0 if args.speed_mode else args.render_delay,
            checkpoint_interval=(
                max(args.checkpoint, 20) if args.speed_mode else args.checkpoint
            ),
            recall_limit=args.recall,
            max_paths=args.max_paths,
            speed_mode=args.speed_mode,
        ),
    )
    benchmark.run()


def _minigrid_study_train(args: argparse.Namespace) -> None:
    log = args.log or args.state.with_suffix(".train.nvblog")
    ledger = args.ledger or args.state.with_suffix(".nvbseeds")
    trainer = MiniGridStudyTrainer(
        args.state,
        log,
        ledger,
        StudyTrainConfig(
            suite_id=args.suite,
            lesson_seed_count=args.lesson_seeds,
            lesson_repetitions=args.lesson_repetitions,
            reduced_episodes=args.reduced_episodes,
            autonomous_episodes=args.autonomous_episodes,
            refinement_episodes=args.refinement_episodes,
            refine_only=args.refine_only,
            remediation_episodes=args.remediation_episodes,
            remediate_only=args.remediate_only,
            mastery_ratio=args.mastery_ratio,
            seed=args.seed,
            render=args.render and not args.speed_mode,
            render_delay=0.0 if args.speed_mode else args.render_delay,
            recall_limit=args.recall,
            max_paths=args.max_paths,
            speed_mode=args.speed_mode,
        ),
    )
    trainer.run()


def _minigrid_study_test(args: argparse.Namespace) -> None:
    log = args.log or args.state.with_suffix(".test.nvblog")
    ledger = args.ledger or args.state.with_suffix(".nvbseeds")
    tester = MiniGridStudyTester(
        args.state,
        log,
        ledger,
        StudyTestConfig(
            suite_id=args.suite,
            episodes=args.episodes,
            seed=args.seed,
            oracle_max_states=args.oracle_max_states,
            render=args.render and not args.speed_mode,
            render_delay=0.0 if args.speed_mode else args.render_delay,
            recall_limit=args.recall,
            max_paths=args.max_paths,
            speed_mode=args.speed_mode,
            test_level=args.level - 1 if args.level is not None else None,
        ),
    )
    tester.run()


def _textworld_train(args: argparse.Namespace) -> None:
    log = args.log or args.state.with_suffix(".text.train.nvblog")
    ledger = args.ledger or args.state.with_suffix(".text.nvbseeds")
    trainer = TextWorldTrainer(
        args.state,
        log,
        ledger,
        TextTrainConfig(
            seed=args.seed,
            lesson_seeds=args.lesson_seeds,
            lesson_repetitions=args.lesson_repetitions,
            reduced_episodes=args.reduced_episodes,
            autonomous_episodes=args.autonomous_episodes,
            mastery_ratio=args.mastery_ratio,
            mastery_window=args.mastery_window,
            recall_limit=args.recall,
            max_paths=args.max_paths,
            speed_mode=args.speed_mode,
        ),
    )
    trainer.run()


def _textworld_test(args: argparse.Namespace) -> None:
    log = args.log or args.state.with_suffix(".text.test.nvblog")
    ledger = args.ledger or args.state.with_suffix(".text.nvbseeds")
    tester = TextWorldTester(
        args.state,
        log,
        ledger,
        TextTestConfig(
            seed=args.seed,
            episodes=args.episodes,
            recall_limit=args.recall,
            max_paths=args.max_paths,
            speed_mode=args.speed_mode,
        ),
    )
    tester.run()


def _add_study_common(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--suite",
        choices=("variable-navigation", "variable-doors", "extreme-mixed"),
        default="variable-navigation",
    )
    command.add_argument("--state", type=Path, default=Path("nvb_minigrid.nvb"))
    command.add_argument("--log", type=Path)
    command.add_argument("--ledger", type=Path)
    command.add_argument("--seed", type=int, default=71)
    command.add_argument("--recall", type=int, default=192)
    command.add_argument("--max-paths", type=int, default=60000)
    command.add_argument("--render", action="store_true")
    command.add_argument("--render-delay", type=float, default=0.12)
    command.add_argument("--speed-mode", action="store_true")


def _add_minigrid_arguments(
    command: argparse.ArgumentParser, *, extreme: bool
) -> None:
    command.add_argument(
        "--environment",
        default=(
            "MiniGrid-ObstructedMaze-Full-v1"
            if extreme
            else "MiniGrid-Empty-5x5-v0"
        ),
    )
    command.add_argument(
        "--state",
        type=Path,
        default=Path("nvb_minigrid_extreme.nvb" if extreme else "nvb_minigrid.nvb"),
    )
    command.add_argument("--episodes", type=int, default=120 if extreme else 200)
    command.add_argument("--evaluations", type=int, default=8 if extreme else 20)
    command.add_argument("--steps", type=int, default=3600 if extreme else 160)
    command.add_argument("--seed", type=int, default=7)
    command.add_argument("--curiosity", type=float, default=0.46 if extreme else 0.32)
    command.add_argument("--novelty", type=float, default=0.09 if extreme else 0.045)
    command.add_argument("--recall", type=int, default=256 if extreme else 192)
    command.add_argument("--horizon", type=int, default=128 if extreme else 32)
    command.add_argument("--max-paths", type=int, default=60000 if extreme else 20000)
    command.add_argument(
        "--actions",
        default=(
            "left,right,forward,pickup,drop,toggle" if extreme else ""
        ),
        help="optionale kommagetrennte Aktionsauswahl",
    )
    command.add_argument(
        "--living-cost",
        type=float,
        default=0.0,
        help="optionaler eigener Schrittpreis; 0 verwendet nur MiniGrid-Belohnungen",
    )
    command.add_argument(
        "--vary-seed",
        action="store_true",
        help="bei jeder Folge eine neue reproduzierbare Welt verwenden",
    )
    command.add_argument(
        "--render",
        action="store_true",
        help="MiniGrid-Fenster ausdrücklich anzeigen",
    )
    command.add_argument(
        "--render-delay",
        type=float,
        default=0.22 if extreme else 0.12,
        help="zusätzliche sichtbare Pause je Handlung in Sekunden",
    )
    command.set_defaults(function=_minigrid)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NVB – Neuronales Virtuelles Brain")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Rohmaterial als .nvba vorbereiten")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("archive", type=Path)
    prepare.add_argument(
        "--force",
        action="store_true",
        help="bestehendes Archiv samt seiner Identität bewusst ersetzen",
    )
    prepare.set_defaults(function=_prepare)

    train = commands.add_parser("train", help="ein begrenztes Lernintervall")
    train.add_argument("archive", type=Path)
    train.add_argument("--state", type=Path, default=Path("nvb_state.nvb"))
    train.add_argument("--cursor", type=Path, default=Path("nvb_training.nvbt"))
    train.add_argument("--pages", type=Path, default=Path("nvb_pages.nvbp"))
    train.add_argument("--units", type=int, default=16)
    train.add_argument("--recall", type=int, default=3)
    train.set_defaults(function=_train)

    ask = commands.add_parser("ask", help="einen Auftrag an das NVB geben")
    ask.add_argument("archive", type=Path)
    ask.add_argument("request")
    ask.add_argument("--state", type=Path, default=Path("nvb_state.nvb"))
    ask.add_argument("--pages", type=Path, default=Path("nvb_pages.nvbp"))
    ask.add_argument("--thoughts", type=int, default=6)
    ask.set_defaults(function=_ask)

    teach = commands.add_parser(
        "teach", help="eine neue Auftrag-Ergebnis-Erfahrung unmittelbar lernen"
    )
    teach.add_argument("archive", type=Path)
    teach.add_argument("request")
    teach.add_argument("answer")
    teach.add_argument("--state", type=Path, default=Path("nvb_state.nvb"))
    teach.add_argument("--pages", type=Path, default=Path("nvb_pages.nvbp"))
    teach.set_defaults(function=_teach)

    judge = commands.add_parser(
        "judge", help="eine NVB-Lösung durch ein beobachtetes Ergebnis bewerten"
    )
    judge.add_argument("archive", type=Path)
    judge.add_argument("request")
    judge.add_argument("correct")
    judge.add_argument("--state", type=Path, default=Path("nvb_state.nvb"))
    judge.add_argument("--pages", type=Path, default=Path("nvb_pages.nvbp"))
    judge.add_argument("--thoughts", type=int, default=6)
    judge.set_defaults(function=_judge)

    chat = commands.add_parser(
        "chat", help="kontinuierlich sprechen, korrigieren und lernen"
    )
    chat.add_argument("archive", type=Path)
    chat.add_argument("--state", type=Path, default=Path("nvb_state.nvb"))
    chat.add_argument("--pages", type=Path, default=Path("nvb_pages.nvbp"))
    chat.add_argument("--thoughts", type=int, default=6)
    chat.set_defaults(function=_chat)

    ui = commands.add_parser(
        "ui", help="read-only Gesamtansicht aller Neuronen öffnen"
    )
    ui.add_argument("--state", type=Path, default=Path("nvb_state.nvb"))
    ui.add_argument("--archive", type=Path, default=Path("training_material.nvba"))
    ui.add_argument("--pages", type=Path, default=Path("nvb_pages.nvbp"))
    ui.set_defaults(function=_ui)

    minigrid = commands.add_parser(
        "minigrid",
        help="NVB in MiniGrid handeln und aus Folgen lernen lassen",
    )
    _add_minigrid_arguments(minigrid, extreme=False)

    minigrid_extreme = commands.add_parser(
        "minigrid-extreme",
        help="extremer Schluessel-Tueren-Hindernis-Test fuer NVB",
    )
    _add_minigrid_arguments(minigrid_extreme, extreme=True)

    benchmark = commands.add_parser(
        "benchmark",
        help="variable MiniGrid-Suite mit Fortschritts- und Fehlerlog",
    )
    benchmark.add_argument(
        "--suite",
        choices=("variable-navigation", "variable-doors", "extreme-mixed"),
        default="variable-navigation",
    )
    benchmark.add_argument("--state", type=Path, default=Path("nvb_benchmark.nvb"))
    benchmark.add_argument("--log", type=Path)
    benchmark.add_argument("--episodes", type=int, default=40)
    benchmark.add_argument("--evaluations", type=int, default=6)
    benchmark.add_argument(
        "--until-mastered",
        action="store_true",
        help="ohne Episodengrenze bis zur sicher beherrschten höchsten Stufe lernen",
    )
    benchmark.add_argument("--seed", type=int, default=71)
    benchmark.add_argument("--checkpoint", type=int, default=5)
    benchmark.add_argument("--recall", type=int, default=192)
    benchmark.add_argument("--max-paths", type=int, default=60000)
    benchmark.add_argument("--render", action="store_true")
    benchmark.add_argument("--render-delay", type=float, default=0.12)
    benchmark.add_argument(
        "--speed-mode",
        action="store_true",
        help="ohne Darstellung, mit gebündelten globalen NVB-Ticks und selteneren Checkpoints",
    )
    benchmark.set_defaults(function=_benchmark)

    study_train = commands.add_parser(
        "minigrid-train",
        help="streng getrennte Lehr-, Hilfsabbau- und autonome Trainingsphase",
    )
    _add_study_common(study_train)
    study_train.add_argument("--lesson-seeds", type=int, default=3)
    study_train.add_argument("--lesson-repetitions", type=int, default=3)
    study_train.add_argument("--reduced-episodes", type=int, default=4)
    study_train.add_argument("--autonomous-episodes", type=int, default=8)
    study_train.add_argument("--refinement-episodes", type=int, default=24)
    study_train.add_argument(
        "--refine-only",
        action="store_true",
        help="gemeisterte Stufe ohne Hilfe auf kuerzere Wege verdichten",
    )
    study_train.add_argument("--remediation-episodes", type=int, default=40)
    study_train.add_argument(
        "--remediate-only",
        action="store_true",
        help="letzte gemeisterte Stufe mit neuen Lehr-Seeds gezielt korrigieren",
    )
    study_train.add_argument("--mastery-ratio", type=float, default=0.75)
    study_train.set_defaults(function=_minigrid_study_train)

    study_test = commands.add_parser(
        "minigrid-test",
        help="read-only Test auf unbekannten Seeds mit isolierter Ideallinie",
    )
    _add_study_common(study_test)
    study_test.add_argument("--episodes", type=int, default=10)
    study_test.add_argument(
        "--level",
        type=int,
        help="optionale 1-basierte Curriculum-Stufe fuer Retentionstests",
    )
    study_test.add_argument("--oracle-max-states", type=int, default=100000)
    study_test.set_defaults(function=_minigrid_study_test)

    text_train = commands.add_parser(
        "textworld-train",
        help="eigene Text-Objektwelt mit Hilfsabbau und unbekannten Kombinationen",
    )
    text_train.add_argument("--state", type=Path, default=Path("nvb_objectworld.nvb"))
    text_train.add_argument("--log", type=Path)
    text_train.add_argument("--ledger", type=Path)
    text_train.add_argument("--seed", type=int, default=211)
    text_train.add_argument("--lesson-seeds", type=int, default=32)
    text_train.add_argument("--lesson-repetitions", type=int, default=4)
    text_train.add_argument("--reduced-episodes", type=int, default=128)
    text_train.add_argument("--autonomous-episodes", type=int, default=400)
    text_train.add_argument("--mastery-ratio", type=float, default=0.75)
    text_train.add_argument("--mastery-window", type=int, default=100)
    text_train.add_argument("--recall", type=int, default=128)
    text_train.add_argument("--max-paths", type=int, default=60000)
    text_train.add_argument("--speed-mode", action="store_true")
    text_train.set_defaults(function=_textworld_train)

    text_test = commands.add_parser(
        "textworld-test",
        help="lernfrei auf neuen Wörtern, Paraphrasen und Kombinationen prüfen",
    )
    text_test.add_argument("--state", type=Path, default=Path("nvb_objectworld.nvb"))
    text_test.add_argument("--log", type=Path)
    text_test.add_argument("--ledger", type=Path)
    text_test.add_argument("--seed", type=int, default=877)
    text_test.add_argument("--episodes", type=int, default=240)
    text_test.add_argument("--recall", type=int, default=128)
    text_test.add_argument("--max-paths", type=int, default=60000)
    text_test.add_argument("--speed-mode", action="store_true")
    text_test.set_defaults(function=_textworld_test)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "units", 0) < 0 or getattr(args, "recall", 0) < 0:
        parser.error("--units und --recall duerfen nicht negativ sein")
    if getattr(args, "thoughts", 1) <= 0:
        parser.error("--thoughts muss positiv sein")
    for name in (
        "episodes",
        "evaluations",
        "steps",
        "recall",
        "max_paths",
        "checkpoint",
        "lesson_seeds",
        "lesson_repetitions",
        "reduced_episodes",
        "autonomous_episodes",
        "refinement_episodes",
        "remediation_episodes",
        "oracle_max_states",
    ):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} muss positiv sein")
    if hasattr(args, "horizon") and args.horizon < 0:
        parser.error("--horizon darf nicht negativ sein")
    if hasattr(args, "curiosity") and args.curiosity < 0.0:
        parser.error("--curiosity darf nicht negativ sein")
    if hasattr(args, "novelty") and args.novelty < 0.0:
        parser.error("--novelty darf nicht negativ sein")
    if hasattr(args, "mastery_ratio") and not 0.0 < args.mastery_ratio <= 1.0:
        parser.error("--mastery-ratio muss groesser 0 und hoechstens 1 sein")
    if hasattr(args, "level") and args.level is not None and args.level <= 0:
        parser.error("--level muss positiv sein")
    if hasattr(args, "render_delay") and args.render_delay < 0.0:
        parser.error("--render-delay darf nicht negativ sein")
    args.function(args)


if __name__ == "__main__":
    main()
