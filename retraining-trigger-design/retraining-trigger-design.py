def retraining_policy(daily_stats: list, config: dict) -> list:
    """
    Returns a list of retraining day numbers.
    """
    drift_thr = config["drift_threshold"]               # strictly greater than -> drift trigger
    perf_thr = config["performance_threshold"]          # strictly less than -> performance trigger
    max_stale = config["max_staleness"]                 # days since retrain >= this -> staleness trigger
    cooldown = config["cooldown"]                       # minimum gap between retrains
    cost = config["retrain_cost"]
    budget = config["budget"]

    result = []
    last = None                                         # None = no retrain yet, so cooldown is already satisfied
    since = 0                                           # days since last retraining
    for rec in daily_stats:
        if budget < cost:                               # budget never grows: no retrain is possible any more
            break
        since += 1                                      # increment BEFORE checking the day
        day = rec["day"]
        if (rec["drift_score"] > drift_thr
                or rec["performance"] < perf_thr
                or since >= max_stale) \
                and (last is None or day - last >= cooldown):   # request AND cooldown (budget checked above)
            result.append(day)
            budget -= cost                              # pay for it
            last = day
            since = 0                                   # reset staleness
    return result