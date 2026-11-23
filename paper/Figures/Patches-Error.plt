# Online Resource 1, composite patches: relative H1 error versus unknowns (Laplace, corner singularity).
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Patches-Error.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Patches-Error." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "unknowns"
set ylabel "relative {/:Italic H}^1 error"
set xr [1e2:1e6]
set yr [1e-6:0.1]
set key bottom left

# fitted rates printed by export_plot_data.py: uniform -0.33, tensor -0.79, composite -0.89
plot "data/local_error.csv" using 5:6 title "composite patches (rate 0.89)"   w lp ls 1, \
     ""                     using 3:4 title "graded tensor grid (rate 0.79)"  w lp ls 2, \
     ""                     using 1:2 title "uniform (rate 0.33)"             w lp ls 3
