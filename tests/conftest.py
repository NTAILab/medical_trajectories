import matplotlib

# Same headless backend as the Docker image (MPLBACKEND=Agg); the local Tk
# install cannot always find tk.tcl, which made plotting tests flaky.
matplotlib.use("Agg")
