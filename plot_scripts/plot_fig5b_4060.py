import matplotlib.pyplot as plt
import numpy as np
import sys, os
import math
import re
from itertools import zip_longest

# Use the classifier's self measurements, baseline, and inclusive tolerance.

HAMMER_ROOT = os.environ['HAMMER_ROOT']
all_addresses = []
actual_conflicts = []
max_delay = -1
min_delay = math.inf


def roundup_m10(x):
    return math.ceil(x / 10.0) * 10


def read_classification_reference(log_file):
    with open(log_file) as f:
        log = f.read()
    baseline = re.search(r"^\(conf-set\): Base delay: (\d+) ns$", log, re.MULTILINE)
    tolerance = re.search(r"^\(conf-set\): Self-timing tolerance: (\d+) ns$", log, re.MULTILINE)
    if ("(conf-set): Self-timing output: classification scan" not in log
            or baseline is None or tolerance is None):
        raise ValueError("Classification self timings or metadata missing; rerun run_fig5_6_4060.sh")
    return int(baseline.group(1)), int(tolerance.group(1))


def initialize_data(all_file, access_time_file, conf_set_file, reference_ns, tolerance_ns):
    global max_delay
    global min_delay
    with open(all_file) as all_f, open(conf_set_file) as conf_f, open(access_time_file) as access_time:
        conflicts = iter(int(line.strip()) for line in conf_f)
        next_conf = next(conflicts, None)
        for index, (line, self_line) in enumerate(zip_longest(all_f, access_time)):
            if line is None or self_line is None:
                raise ValueError("Pair and self timing files have different lengths")
            addr_time = int(self_line.strip())
            val = int(line.strip())
            if index * 256 == next_conf:
                actual_conflicts.append(val)
                next_conf = next(conflicts, None)
            elif abs(addr_time - reference_ns) <= tolerance_ns:
                all_addresses.append(val)

            max_delay = max(max_delay, val)
            min_delay = min(min_delay, val)
        if next_conf is not None:
            raise ValueError("Conflict offsets do not match the timing scan")
        if min_delay == math.inf:
            raise ValueError("Timing scan is empty")

    min_delay = round(min_delay, -1)
    max_delay = roundup_m10(max_delay) + 1


all_file = f"{HAMMER_ROOT}/results/fig5_6_4060/CONFLICT_TIMING.txt"
access_time_file = f"{HAMMER_ROOT}/results/fig5_6_4060/BASE_TIMING.txt"
conf_set_file = f"{HAMMER_ROOT}/results/fig5_6_4060/CONF_SET_0.txt"

reference_ns, tolerance_ns = read_classification_reference(
    f"{HAMMER_ROOT}/results/fig5_6_4060/conf_set.log")
print(f"[plot_fig5b_4060] Using classification baseline: {reference_ns} ns "
      f"(+/- {tolerance_ns} ns, inclusive)")

initialize_data(all_file, access_time_file, conf_set_file, reference_ns, tolerance_ns)
counts_all, bins = np.histogram(all_addresses, bins=range(min_delay, max_delay, 10))
counts_actual, _ = np.histogram(actual_conflicts, bins=range(min_delay, max_delay, 10))

# # Sample data
categories = list(range(min_delay, max_delay, 10))
categories.pop()

# # Setting the positions and width for the bars
bar_width = 0.3
r1 = np.arange(len(categories))
r1 = [x + bar_width * 0.5 for x in r1]
r2 = [x + bar_width for x in r1]

fig,ax = plt.subplots()
fig.set_size_inches(10, 3)
ax.tick_params(axis='both', which='major', labelsize=16, left=False)
ax.tick_params(axis='both', which='minor', labelsize=16, left=False)
# Creating the bar plot
for x in ax.spines.values():
    x.set_alpha(0.5)
    x.set_edgecolor('grey') 
plt.grid(axis='y', color='grey', linestyle='-', alpha=0.5,zorder=0)
plt.bar(r1, counts_all, width=bar_width, label='Different Bank', edgecolor = "black", linewidth=1,zorder=3)
plt.bar(r2, counts_actual, width=bar_width, label='Same Bank', edgecolor = "black", linewidth=1,zorder=3)

# # Adding labels
# plt.xlabel('Back-Off Threshold, $N_{BO}$', fontsize=22)
plt.ylabel('Addresses\n(256B apart)', fontsize=22)
ax.yaxis.label.set_color('white')
plt.xlabel('Time (ns)', fontsize=22)
plt.xticks([r + bar_width for r in range(len(categories))], [f"{r}" for r in categories])
plt.yscale('log')

# Set custom y-ticks
plt.yticks([1e2, 1e4, 1e6, 1e8], ['10^2', '10^4', '10^6', '10^8'])

# Adding legend
handles, labels = ax.get_legend_handles_labels()
plt.legend(
    loc="upper center",
    fontsize=16,
    ncols=5,
    bbox_to_anchor=(0.5, 1.24))

fig.savefig(f"{HAMMER_ROOT}/results/fig5_6_4060/fig5b.pdf", transparent=True, format="pdf", bbox_inches="tight")
