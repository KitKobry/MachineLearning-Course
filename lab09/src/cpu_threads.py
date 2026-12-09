from benchmark import thread_scaling

def run(model, sample, config):
    return thread_scaling(
        model, sample, config["thread_counts"],
        int(config["warmup_runs"]), int(config["repetitions"])
    )
