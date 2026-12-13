def search_report(result):
    """Root statistics from the completed search, from the mover's perspective."""
    return {
        "move": result.move,
        "value": result.value,
        "simulations": result.simulations,
        "seconds": result.seconds,
        "candidates": [
            {"move": move, "visits": visits, "value": result.action_values[move],
             "prior": result.priors[move]}
            for move, visits in result.visits.items()
        ],
    }
