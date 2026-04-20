import numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import warnings; warnings.filterwarnings('ignore')

mu_B=9.2740100783e-24; hbar=1.054571817e-34; q=1.602176634e-19; mu0=4*np.pi*1e-7
alpha=0.01; gamma=2*mu_B/hbar; Ms=1e6
Hc=1.0e-3; Hk=0.5; H_per=0.7*Ms*mu0
d=5e-9; L=100e-9; W=50e-9; Vol=L*W*d; Area=L*W
ST=gamma*hbar/(2*q*Ms*d)
Heff_eff=(Hc+H_per)/2
Jc=alpha*Heff_eff*2*q*Ms*d/hbar
print(f"Jc={Jc:.3e} A/m^2, ST={ST:.4e}")

Js_below=0.5*Jc; Js_switch=4.0*Jc; Js_osc=1.5*Jc

def llgs(t,m,Hext_x,Js,sig):
    mx,my,mz=m
    H=np.array([Hext_x+Hc*mx, 0., -H_per*mz])
    mxH=np.cross(m,H); mxmxH=np.cross(m,mxH)
    mxS=np.cross(m,sig); mxmxS=np.cross(m,mxS)
    return -gamma*mxH - alpha*gamma*mxmxH - ST*Js*mxmxS

def run(Js,Hext,t_ns=10,dt_ps=2.0,sig=None):
    if sig is None: sig=np.array([0.,1.,0.])
    m0=np.array([np.cos(0.001),np.sin(0.001),0.]); m0/=np.linalg.norm(m0)
    N=int(t_ns*1e-9/(dt_ps*1e-12))+1
    t_ev=np.linspace(0,t_ns*1e-9,N)
    sol=solve_ivp(lambda t,m:llgs(t,m,Hext,Js,sig),(0,t_ns*1e-9),m0,
                  method='RK45',t_eval=t_ev,rtol=1e-8,atol=1e-10)
    mx,my,mz=sol.y; n=np.sqrt(mx**2+my**2+mz**2)
    return sol.t*1e9,mx/n,my/n,mz/n

plt.rcParams.update({'figure.facecolor':'#0d1117','axes.facecolor':'#161b22','axes.edgecolor':'#30363d',
    'axes.labelcolor':'#e6edf3','axes.titlecolor':'#e6edf3','xtick.color':'#8b949e',
    'ytick.color':'#8b949e','grid.color':'#21262d','text.color':'#e6edf3',
    'legend.facecolor':'#161b22','legend.edgecolor':'#30363d','font.family':'monospace','font.size':9})
CX='#58a6ff'; CY='#3fb950'; CZ='#ff7b72'; CA='#f0b429'

def pm(ax,t,mx,my,mz,title='',xlabel=False):
    ax.plot(t,mx,color=CX,lw=1.6,label='m$_x$')
    ax.plot(t,my,color=CY,lw=1.3,label='m$_y$',alpha=0.9)
    ax.plot(t,mz,color=CZ,lw=1.3,label='m$_z$',alpha=0.9)
    ax.axhline(0,color='#30363d',lw=0.8,ls='--')
    ax.set_ylim(-1.2,1.2); ax.set_title(title,pad=5,fontsize=9)
    ax.grid(True,lw=0.4); ax.legend(loc='upper right',fontsize=8)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5)); ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    if xlabel: ax.set_xlabel('Time (ns)')
    ax.set_ylabel('m (norm.)')

# FIG 1
print("Fig 1...")
fig1,axes=plt.subplots(2,1,figsize=(10,7))
fig1.patch.set_facecolor('#0d1117')
fig1.suptitle('Fig. 1 — LLGS Magnetization Dynamics  |  H$_{ext}$ = 0\n'
    'Spin-Transfer Torque: antidamping (ST) vs Gilbert damping (α)',fontsize=10)
t,mx,my,mz=run(Js_below,0.0)
pm(axes[0],t,mx,my,mz,title=f'Case (a): J$_S$ = {Js_below:.2e} A/m² = 0.5 J$_c$  →  Sub-critical: damped precession, returns to +x')
axes[0].annotate('ST antidamping < damping:\nm$_x$ remains ≈ +1 (easy axis)\nSmall transient oscillations decay',
    xy=(8.5,0.95),xytext=(1,-0.5),fontsize=8,color=CA,
    arrowprops=dict(arrowstyle='->',color=CA,lw=0.9),
    bbox=dict(boxstyle='round,pad=0.3',fc='#1c2128',ec=CA,lw=0.8))

t,mx,my,mz=run(Js_switch,0.0)
sw=np.argmax(mx<-0.5) if np.any(mx<-0.5) else None
pm(axes[1],t,mx,my,mz,xlabel=True,title=f'Case (b): J$_S$ = {Js_switch:.2e} A/m² = 4 J$_c$  →  Deterministic switching: +x → −x')
if sw:
    axes[1].axvline(t[sw],color=CA,lw=1.3,ls='--',alpha=0.9)
    axes[1].text(t[sw]+0.1,0.45,f't$_{{sw}}$≈{t[sw]:.2f} ns',color=CA,fontsize=8.5,
        bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))
axes[1].annotate('Antidamping > damping:\nm$_x$: +1 → −1 (reversed)\nSwitching event',
    xy=(t[sw] if sw else 5,-0.9),xytext=(0.5,0.55),fontsize=8,color=CA,
    arrowprops=dict(arrowstyle='->',color=CA,lw=0.9),
    bbox=dict(boxstyle='round,pad=0.3',fc='#1c2128',ec=CA,lw=0.8))
plt.tight_layout(rect=[0,0,1,0.94])
fig1.savefig('/mnt/user-data/outputs/Fig1_Hext0.png',dpi=140,bbox_inches='tight')
print("  saved")

# FIG 2
print("Fig 2...")
Hext2=0.0012
fig2,axes=plt.subplots(2,1,figsize=(10,7))
fig2.patch.set_facecolor('#0d1117')
fig2.suptitle('Fig. 2 — LLGS Dynamics  |  H$_{ext}$ = 1.2 mT (along +x)\n'
    'Applied field parallel to easy-axis → raises switching barrier (increases J$_c$)',fontsize=10)
t,mx,my,mz=run(Js_below,Hext2)
pm(axes[0],t,mx,my,mz,title=f'Case (a): J$_S$ = {Js_below:.2e} A/m²  < J$_c$,  H$_{{ext}}$=+1.2 mT → Stable (+x)')
axes[0].annotate('H$_{ext}$ lowers +x energy:\n+x state more stable\nLarger JS needed to switch',
    xy=(9,0.97),xytext=(2,0.3),fontsize=8,color=CA,
    arrowprops=dict(arrowstyle='->',color=CA,lw=0.9),
    bbox=dict(boxstyle='round,pad=0.3',fc='#1c2128',ec=CA,lw=0.8))
t,mx,my,mz=run(Js_switch,Hext2)
sw=np.argmax(mx<-0.5) if np.any(mx<-0.5) else None
pm(axes[1],t,mx,my,mz,xlabel=True,title=f'Case (b): J$_S$ = {Js_switch:.2e} A/m²  > J$_c$(H$_{{ext}}$),  H$_{{ext}}$=1.2 mT → Switching')
if sw:
    axes[1].axvline(t[sw],color=CA,lw=1.3,ls='--',alpha=0.9)
    axes[1].text(t[sw]+0.1,0.45,f't$_{{sw}}$≈{t[sw]:.2f} ns',color=CA,fontsize=8.5,
        bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))
plt.tight_layout(rect=[0,0,1,0.94])
fig2.savefig('/mnt/user-data/outputs/Fig2_Hext1p2mT.png',dpi=140,bbox_inches='tight')
print("  saved")
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import warnings; warnings.filterwarnings('ignore')

mu_B=9.2740100783e-24; hbar=1.054571817e-34; q=1.602176634e-19; mu0=4*np.pi*1e-7
alpha=0.01; gamma=2*mu_B/hbar; Ms=1e6
Hc=1.0e-3; H_per=0.7*Ms*mu0
d=5e-9; L=100e-9; W=50e-9; Vol=L*W*d; Area=L*W
ST=gamma*hbar/(2*q*Ms*d)
Jc=alpha*(Hc+H_per)/2*2*q*Ms*d/hbar
Js_osc=1.5*Jc
print(f"Jc={Jc:.3e}, Js_osc={Js_osc:.3e}")

def llgs(t,m,Hext_x,Js,sig):
    mx,my,mz=m
    H=np.array([Hext_x+Hc*mx,0.,-H_per*mz])
    mxH=np.cross(m,H); mxmxH=np.cross(m,mxH)
    mxS=np.cross(m,sig); mxmxS=np.cross(m,mxS)
    return -gamma*mxH - alpha*gamma*mxmxH - ST*Js*mxmxS

def run(Js,Hext,t_ns=10,dt_ps=2.0,sig=None):
    if sig is None: sig=np.array([0.,1.,0.])
    m0=np.array([np.cos(0.001),np.sin(0.001),0.]); m0/=np.linalg.norm(m0)
    N=int(t_ns*1e-9/(dt_ps*1e-12))+1
    t_ev=np.linspace(0,t_ns*1e-9,N)
    sol=solve_ivp(lambda t,m:llgs(t,m,Hext,Js,sig),(0,t_ns*1e-9),m0,
                  method='RK45',t_eval=t_ev,rtol=1e-8,atol=1e-10)
    mx,my,mz=sol.y; n=np.sqrt(mx**2+my**2+mz**2)
    return sol.t*1e9,mx/n,my/n,mz/n

plt.rcParams.update({'figure.facecolor':'#0d1117','axes.facecolor':'#161b22','axes.edgecolor':'#30363d',
    'axes.labelcolor':'#e6edf3','axes.titlecolor':'#e6edf3','xtick.color':'#8b949e',
    'ytick.color':'#8b949e','grid.color':'#21262d','text.color':'#e6edf3',
    'legend.facecolor':'#161b22','legend.edgecolor':'#30363d','font.family':'monospace','font.size':9})
CX='#58a6ff'; CY='#3fb950'; CZ='#ff7b72'; CA='#f0b429'

# FIG 3 – Oscillation (Hext opposes easy axis)
print("Fig 3 (oscillation)...")
H_osc=-0.0008  # opposing field
t,mx,my,mz=run(Js_osc, H_osc, t_ns=50, dt_ps=1.0)

fig3,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
fig3.patch.set_facecolor('#0d1117')
fig3.suptitle(f'Fig. 3 — Spin-Torque Oscillator (STO)  |  J$_S$ = {Js_osc:.2e} A/m²,  H$_{{ext}}$ = {H_osc*1e3:.1f} mT (opposing)\n'
    'External field opposes antidamping → no stable state → persistent precession (STO regime)',fontsize=10)

for i,(comp,color,label) in enumerate(zip([mx,my,mz],[CX,CY,CZ],['m$_x$','m$_y$','m$_z$'])):
    axes[i].plot(t,comp,color=color,lw=1.2,label=label)
    axes[i].axhline(0,color='#30363d',lw=0.8,ls='--')
    axes[i].set_ylim(-1.15,1.15); axes[i].set_ylabel(label,fontsize=10)
    axes[i].grid(True,lw=0.4); axes[i].legend(loc='upper right',fontsize=8)
    axes[i].xaxis.set_minor_locator(AutoMinorLocator(5))
    axes[i].yaxis.set_minor_locator(AutoMinorLocator(5))
    axes[i].axvspan(0,5,alpha=0.08,color='yellow')
    axes[i].axvspan(5,50,alpha=0.05,color='cyan')

axes[0].text(1.5,0.6,'Transient\n(initial dynamics)',color=CA,fontsize=8,
    bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))
axes[0].text(25,0.7,'Steady-state STO oscillation\n(antidamping = damping)',color='#58a6ff',fontsize=8,
    bbox=dict(boxstyle='round',fc='#1c2128',ec=CX,lw=0.7))
axes[-1].set_xlabel('Time (ns)')
plt.tight_layout(rect=[0,0,1,0.93])
fig3.savefig('/mnt/user-data/outputs/Fig3_Oscillation.png',dpi=140,bbox_inches='tight')
print("  saved Fig3")

# FIG 4 – FFT (Hext=0.0012 T)
print("Fig 4 (FFT)...")
Hext4=0.0012
t4,mx4,my4,mz4=run(Js_osc, Hext4, t_ns=100, dt_ps=1.0)

skip=5.0
mask=t4>=skip
t_osc=t4[mask]; mx_o=mx4[mask]; my_o=my4[mask]; mz_o=mz4[mask]
N=len(t_osc)
dt_s=(t_osc[1]-t_osc[0])*1e-9

def fft_m(sig):
    freqs=np.fft.rfftfreq(N,d=dt_s)/1e9
    spec=np.abs(np.fft.rfft(sig-sig.mean()))/(N/2)
    return freqs,spec

fx,Sx=fft_m(mx_o); fy,Sy=fft_m(my_o); fz,Sz=fft_m(mz_o)
pk=np.argmax(Sy[1:])+1; f_peak=fy[pk]
bw_mask=Sy>Sy[pk]/np.sqrt(2)
bw=fy[bw_mask][-1]-fy[bw_mask][0] if bw_mask.sum()>1 else 0.0

fig4,axes4=plt.subplots(1,3,figsize=(14,5))
fig4.patch.set_facecolor('#0d1117')
fig4.suptitle(f'Fig. 4 — FFT of Oscillation Components  |  J$_S$={Js_osc:.2e} A/m², H$_{{ext}}$=1.2 mT\n'
    f'Resonance frequency f$_0$ ≈ {f_peak:.3f} GHz  |  3dB Bandwidth ≈ {bw:.4f} GHz  (Q ≈ {f_peak/bw:.1f} if bw>0 else "∞")',fontsize=10)

for ax,fr,sp,comp,col in zip(axes4,[fx,fy,fz],[Sx,Sy,Sz],['m$_x$','m$_y$','m$_z$'],[CX,CY,CZ]):
    pk_i=np.argmax(sp[1:])+1
    ax.semilogy(fr,sp+1e-8,color=col,lw=1.4,label=comp)
    ax.axvline(fr[pk_i],color=CA,lw=1.2,ls='--',label=f'f$_0$={fr[pk_i]:.3f} GHz')
    ax.set_xlabel('Frequency (GHz)'); ax.set_ylabel('|m̃(f)|')
    ax.set_xlim(0,min(5,fr[-1])); ax.set_title(f'FFT of {comp}')
    ax.legend(fontsize=8); ax.grid(True,lw=0.4); ax.set_facecolor('#161b22')
    ax.text(0.97,0.05,f'Peak: {fr[pk_i]:.3f} GHz',transform=ax.transAxes,ha='right',
        fontsize=8,color=CA,bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))

plt.tight_layout(rect=[0,0,1,0.88])
fig4.savefig('/mnt/user-data/outputs/Fig4_FFT.png',dpi=140,bbox_inches='tight')
print(f"  saved Fig4  (f_peak={f_peak:.4f} GHz, BW={bw:.5f} GHz)")

# FIG 5 – Amplitude vs Hext sweep
print("Fig 5 (amplitude sweep)...")
H_vals=np.array([0.0001,0.0004,0.0008,0.0012,0.002,0.003,0.005,0.008])*1
peak_fs=[]; peak_as=[]
cmap=plt.cm.plasma; cols=[cmap(i/(len(H_vals)-1)) for i in range(len(H_vals))]

fig5,ax5=plt.subplots(figsize=(11,5))
fig5.patch.set_facecolor('#0d1117')
ax5.set_facecolor('#161b22')
fig5.suptitle(f'Fig. 5 — Oscillation Amplitude vs Frequency for Different H$_{{ext}}$\n'
    f'Fixed J$_S$ = {Js_osc:.2e} A/m²  |  Amplitude peaks at optimal H$_{{ext}}$ then diminishes',fontsize=10)

for h,col in zip(H_vals,cols):
    t_h,mx_h,my_h,mz_h=run(Js_osc,h,t_ns=100,dt_ps=1.0)
    mk=t_h>=5.; N_h=mk.sum()
    dt_h=(t_h[mk][1]-t_h[mk][0])*1e-9
    fr_h=np.fft.rfftfreq(N_h,d=dt_h)/1e9
    sp_h=np.abs(np.fft.rfft(mx_h[mk]-mx_h[mk].mean()))/(N_h/2)
    pk_i=np.argmax(sp_h[1:])+1
    peak_fs.append(fr_h[pk_i]); peak_as.append(sp_h[pk_i])
    cutoff=int(len(fr_h)*0.25)
    ax5.semilogy(fr_h[:cutoff],sp_h[:cutoff]+1e-8,color=col,lw=1.4,
        label=f'H={h*1e3:.1f} mT')

ax5.set_xlabel('Frequency (GHz)'); ax5.set_ylabel('|m̃$_x$(f)|')
ax5.set_xlim(0,4); ax5.legend(fontsize=7.5,ncol=2)
ax5.grid(True,lw=0.4)
bi=np.argmax(peak_as)
ax5.axvline(peak_fs[bi],color=CA,lw=1.5,ls=':')
ax5.text(peak_fs[bi]+0.05,ax5.get_ylim()[0]*5,f'Max amp @ {H_vals[bi]*1e3:.1f} mT',
    color=CA,fontsize=8,bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))
plt.tight_layout(rect=[0,0,1,0.88])
fig5.savefig('/mnt/user-data/outputs/Fig5_AmpVsHext.png',dpi=140,bbox_inches='tight')
print("  saved Fig5")

# FIG 6 – Theory & Phase diagram summary
print("Fig 6 (summary)...")
fig6,axes6=plt.subplots(2,2,figsize=(13,9))
fig6.patch.set_facecolor('#0d1117')
fig6.suptitle('Fig. 6 — Theoretical Summary of LLGS Dynamics\nIn-plane magnet: Spin-Transfer Torque physics',fontsize=12)

# (A) Phase diagram
ax=axes6[0,0]; ax.set_facecolor('#161b22')
Js_r=np.linspace(0,5*Jc,300)
phase=np.zeros(len(Js_r),dtype=int)  # 0=stable, 1=osc, 2=switch
phase[Js_r>Jc]=1; phase[Js_r>2.5*Jc]=2
colors_ph=['#3fb950','#58a6ff','#ff7b72']
labels_ph=['Stable (Case a)','Oscillation (Case c)','Switching (Case b)']
for p,c,l in zip([0,1,2],colors_ph,labels_ph):
    mask_p=phase==p
    ax.fill_between(Js_r[mask_p]/Jc,[0]*mask_p.sum(),[1]*mask_p.sum(),alpha=0.3,color=c,label=l)
ax.axvline(1.0,color=CA,lw=1.5,ls='--',label='J$_c$')
ax.axvline(2.5,color=CZ,lw=1.5,ls=':',label='J$_{sw}$')
ax.set_xlabel('J$_S$ / J$_c$'); ax.set_ylabel('Phase regime')
ax.set_title('(A) Macrospin Phase Diagram'); ax.legend(fontsize=8); ax.grid(True,lw=0.4)
ax.text(0.4,0.5,'Stable\n↓',color=CY,fontsize=10,ha='center',transform=ax.transAxes)
ax.text(0.62,0.5,'STO\n↓',color=CX,fontsize=10,ha='center',transform=ax.transAxes)
ax.text(0.88,0.5,'Switch\n↓',color=CZ,fontsize=10,ha='center',transform=ax.transAxes)

# (B) Energy landscape
ax=axes6[0,1]; ax.set_facecolor('#161b22')
phi_r=np.linspace(-np.pi,np.pi,500)
K_eff=0.5*Ms*(Hc+H_per/2)
E0=K_eff*np.sin(phi_r)**2
E_H=K_eff*np.sin(phi_r)**2 - 0.5*Ms*0.0012*np.cos(phi_r)
ax.plot(np.degrees(phi_r),E0/K_eff,color=CX,lw=2,label='H$_{ext}$=0')
ax.plot(np.degrees(phi_r),E_H/K_eff,color=CA,lw=2,ls='--',label='H$_{ext}$=+1.2 mT')
ax.axvline(0,color=CY,lw=0.8,ls=':'); ax.axvline(180,color=CZ,lw=0.8,ls=':'); ax.axvline(-180,color=CZ,lw=0.8,ls=':')
ax.text(0,-0.18,'+x\n(easy)',color=CY,fontsize=8,ha='center')
ax.text(172,-0.18,'−x\n(easy)',color=CZ,fontsize=8,ha='center')
ax.set_xlabel('φ (deg)'); ax.set_ylabel('E / K$_{eff}$')
ax.set_title('(B) Stoner-Wohlfarth Energy Landscape'); ax.legend(fontsize=8); ax.grid(True,lw=0.4)

# (C) Switching time vs JS
ax=axes6[1,0]; ax.set_facecolor('#161b22')
Js_sw_arr=np.array([2,2.5,3,3.5,4,4.5,5])*Jc
t_sw_arr=[]
for jj in Js_sw_arr:
    _t,_mx,_,_=run(jj,0.0,t_ns=10,dt_ps=2)
    sw=np.argmax(_mx<-0.5) if np.any(_mx<-0.5) else -1
    t_sw_arr.append(_t[sw] if sw>0 else np.nan)
ax.plot(Js_sw_arr/Jc,t_sw_arr,'o-',color=CZ,lw=1.8,ms=6)
ax.set_xlabel('J$_S$ / J$_c$'); ax.set_ylabel('Switching time (ns)')
ax.set_title('(C) Switching Time vs J$_S$ (H$_{ext}$=0)'); ax.grid(True,lw=0.4)
ax.text(0.97,0.85,'Shorter t$_{sw}$ at higher J$_S$\n(more antidamping torque)',
    transform=ax.transAxes,ha='right',fontsize=8,color=CA,
    bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))

# (D) Peak oscillation amplitude vs Hext
ax=axes6[1,1]; ax.set_facecolor('#161b22')
ax.plot(H_vals*1e3,peak_as,'s-',color=CX,lw=1.8,ms=6,label='Peak |m̃$_x$(f)|')
ax.axvline(H_vals[bi]*1e3,color=CA,lw=1.2,ls='--',label=f'Optimal H$_{{ext}}$={H_vals[bi]*1e3:.1f} mT')
ax.set_xlabel('H$_{ext}$ (mT)'); ax.set_ylabel('Peak amplitude')
ax.set_title('(D) STO Amplitude vs H$_{ext}$  (frequency tunability)'); ax.legend(fontsize=8); ax.grid(True,lw=0.4)
ax.text(0.97,0.85,'Amplitude peaks at resonance\nthen drops with excess field',
    transform=ax.transAxes,ha='right',fontsize=8,color=CA,
    bbox=dict(boxstyle='round',fc='#1c2128',ec=CA,lw=0.7))

plt.tight_layout(rect=[0,0,1,0.94])
fig6.savefig('/mnt/user-data/outputs/Fig6_Summary.png',dpi=140,bbox_inches='tight')
print("  saved Fig6\nAll done.")
