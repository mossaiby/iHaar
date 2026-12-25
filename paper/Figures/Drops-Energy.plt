# Drop formation with degenerate mobility: free energy versus scaled time for three values of epsilon.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Drops-Energy.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Drops-Energy." . fmt
load "common.gp"

#set grid
set logscale x
set format x "10^{/*0.7 %L}"
set format y "%.2f"

set xlabel "scaled time {/:Italic t}/{/:Italic ε}^2"
set ylabel "free energy"
set xr [10:1e8]
set yr [-0.06:0.05]
set xtics 1e1, 1e2
set ytics 0.02
set mxtics 1
set key top right

# last series: values read from the curve of Fig. 5 of Gomez et al. (2008)
$gomez << EOD
900,-0.020
9000,-0.030
45000,-0.045
EOD
plot "data/pf_energy.csv" using 1:2 title "{/:Italic ε} = 0.0183, 256^2" w l ls 2, \
     ""                   using 3:4 title "{/:Italic ε} = 0.01, 512^2"   w l ls 4, \
     ""                   using 5:6 title "{/:Italic ε} = 0.001, 4096^2" w l ls 1, \
     $gomez               using 1:2 title "Gómez et al., {/:Italic ε} = 0.0183" w p ls 3 pt 7 ps 0.5
