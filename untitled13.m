%% EVTOL_V5_FULL_WITH_ML_THERMAL_SUPERVISOR_PROGRESS.m
% Full MATLAB-only: weather + schedule + battery ECM + thermal + airflow cooling + derate
% + ML thermal-risk model + ML supervisor (chooses speedScale/gustScale)
% + PROGRESS PRINTS so you can see MATLAB is working.

clear; clc; close all; rng(4);

%% ================= BASE PARAMETERS =================
Route.D_m        = 22e3;
Route.Tsched_s   = 14*60;
Route.Va_min     = 10;
Route.Va_max     = 85;

dt   = 0.2;
Tcap = 25*60;
tvec = (0:dt:Tcap)';

Veh.P_hover0      = 150e3;
Veh.P_trans_extra = 50e3;
Veh.P_app_extra   = 20e3;
Veh.a3 = 16;
Veh.b1 = 2.2e6;
Veh.c0 = 35e3;
Veh.gust_gain0    = 800;

%% ================= IMPROVED BATTERY =================
Batt.E_nom_Wh  = 220e3;
Batt.V_nom     = 820;
Batt.Q_Ah      = Batt.E_nom_Wh / Batt.V_nom;   % correct [Ah]
Batt.SOC0      = 0.95;
Batt.OCV0      = 780;
Batt.OCV1      = 920;

Batt.R0_25C    = 0.022;
Batt.R1_25C    = 0.009;
Batt.C1        = 6000;
Batt.alphaR    = 0.012;
Batt.R_age     = 1.0;

%% ================= IMPROVED THERMAL =================
Therm.Cth = 240e3;
Therm.Rth = 0.025;       % base; improved by airflow model
Therm.T0  = 20;
Therm.Tmax= 65;

Vmin = 600;
Imax = 2200;

%% ================= WEATHER (TEST SCENARIO) =================
scen.Tamb0C     = 10;
scen.wind_mean  = 3;
scen.gust_sigma = 2;
scen.tau_gust   = 3;

pol0.speedScale = 1.0;
pol0.gustScale  = 1.0;

%% ================= ML THERMAL RISK SUPERVISOR SETTINGS =================
MLRisk.N_train_missions = 80;      % 50–150 ok
MLRisk.subsample = 8;
MLRisk.p_thresh = 0.15;
MLRisk.replan_every_s = 10;

MLRisk.actions_speedScale = [1.00 0.92 0.85 0.78];
MLRisk.actions_gustScale  = [1.00 0.85 0.70];

MLRisk.noiseSOC  = 0.003;
MLRisk.noiseT    = 0.4;
MLRisk.noiseWind = 0.6;
MLRisk.noiseVa   = 0.5;

MLRisk.wRisk   = 100;
MLRisk.wDelay  = 10;
MLRisk.wComfort= 2;

%% ================= TRAIN ML MODEL =================
fprintf('\n[ML] Generating thermal-risk training data (%d missions)...\n', MLRisk.N_train_missions);
[mdlThermRisk, featInfo] = trainThermalRiskModel(tvec, dt, Route, Veh, Batt, Therm, Vmin, Imax, MLRisk);
fprintf('[ML] Training complete.\n');

%% ================= RUN ML-SUPERVISED MISSION =================
fprintf('[SIM] Starting ML-supervised mission...\n');
out = simulateMission_MLsupervisor(tvec, dt, Route, Veh, Batt, Therm, Vmin, Imax, scen, pol0, ...
    mdlThermRisk, featInfo, MLRisk);

fprintf('\nSanity check (ML supervised):\n');
fprintf('End time  = %.2f min\n', out.t_s(end)/60);
fprintf('Distance  = %.2f km\n', out.dist_m(end)/1000);
fprintf('Failed    = %d\n', out.failed);
fprintf('FailCause = %s\n', out.failCause);

%% ================= PLOTS =================
tt = out.t_s/60;

figure; plot(tt, out.dist_m/1000); grid on;
xlabel('Time [min]'); ylabel('Distance [km]'); title('Route progress');

figure; plot(tt, out.Tpk_C); hold on; yline(Therm.Tmax,'--');
xlabel('Time [min]'); ylabel('Temp [C]'); grid on; title('Pack temperature');

figure; plot(tt, out.Vpk_V); hold on; yline(Vmin,'--');
xlabel('Time [min]'); ylabel('Voltage [V]'); grid on; title('Pack voltage');

figure; plot(tt, out.Va_cmd_ms); grid on;
xlabel('Time [min]'); ylabel('Airspeed [m/s]'); title('Commanded airspeed');

figure; plot(tt, out.pTherm); hold on; yline(MLRisk.p_thresh,'--');
xlabel('Time [min]'); ylabel('ML P(T_{max} before arrival)'); grid on;
title('ML thermal-risk signal');

%% ========================= FUNCTIONS =========================

function [mdlC, featInfo] = trainThermalRiskModel(tvec, dt, Route, Veh, Batt, Therm, Vmin, Imax, MLRisk)
X = []; y = [];

for m = 1:MLRisk.N_train_missions
    if mod(m,10)==0
        fprintf('[ML] training mission %d/%d\n', m, MLRisk.N_train_missions);
    end

    scen = randomScenarioForTraining();

    % randomize pack/thermal for robustness
    Batt_m = Batt;
    Batt_m.R_age  = 1.0 + 0.5*rand;
    Batt_m.R0_25C = Batt.R0_25C*(0.9 + 0.25*rand);
    Batt_m.R1_25C = Batt.R1_25C*(0.9 + 0.25*rand);

    Therm_m = Therm;
    Therm_m.Rth = Therm.Rth*(0.85 + 0.35*rand);
    Therm_m.Cth = Therm.Cth*(0.85 + 0.35*rand);

    pol.speedScale = MLRisk.actions_speedScale(randi(numel(MLRisk.actions_speedScale)));
    pol.gustScale  = MLRisk.actions_gustScale(randi(numel(MLRisk.actions_gustScale)));

    out = simulateMission_v5Core(tvec, dt, Route, Veh, Batt_m, Therm_m, Vmin, Imax, scen, pol);

    idx = 1:MLRisk.subsample:numel(out.t_s);

    for ii = 1:numel(idx)
        k = idx(ii);
        if out.dist_m(k) >= Route.D_m, continue; end

        violates = any(out.Tpk_C(k:end) >= Therm_m.Tmax) || out.failed;
        y = [y; violates];

        SOCm  = out.SOC(k)   + MLRisk.noiseSOC*randn;
        Tm    = out.Tpk_C(k) + MLRisk.noiseT*randn;
        Windm = out.Wind_ms(k) + MLRisk.noiseWind*randn;

        dist_rem = max(Route.D_m - out.dist_m(k), 0);
        time_rem = max(Route.Tsched_s - out.t_s(k), 0);

        feat = buildThermFeatures( ...
            SOCm, Tm, Windm, out.gust_ms(k), out.Va_cmd_ms(k), dist_rem, time_rem, ...
            pol.speedScale, pol.gustScale, out.Pveh_W(k));

        X = [X; feat];
    end
end

featInfo.nFeat = size(X,2);

if exist('fitcensemble','file')==2
    mdlC = fitcensemble(X, y, 'Method','Bag', 'NumLearningCycles', 250, 'Learners','Tree', 'ClassNames',[false true]);
else
    Xlin = [ones(size(X,1),1), X];
    w0 = zeros(size(Xlin,2),1);
    w = logisticTrain(Xlin, y, w0);
    mdlC = struct('w', w);
end
end

function out = simulateMission_MLsupervisor(tvec, dt, Route, Veh, Batt, Therm, Vmin, Imax, scen, pol0, mdlC, featInfo, MLRisk)
N = numel(tvec);
[t, Tamb, Wind, gust] = makeWeather(tvec, dt, scen);

SOC=zeros(N,1); Tpk=zeros(N,1); V1=zeros(N,1);
Vpk=zeros(N,1); Ipk=zeros(N,1);
Pveh=zeros(N,1); dist=zeros(N,1);
Va_cmd=zeros(N,1); Vg=zeros(N,1);
pTherm=zeros(N,1);

SOC(1)=Batt.SOC0; Tpk(1)=Therm.T0; V1(1)=0;

failed=false; failCause="OK"; kEnd=1;
pol = pol0;
nextReplan = 0;

progressEveryK = max(1, round(20/dt)); % print every ~20 seconds sim time

for k=1:N-1
    kEnd = k;

    dist_rem = max(Route.D_m - dist(k),0);
    time_rem = max(Route.Tsched_s - t(k),1e-3);

    if dist(k)>=Route.D_m
        break
    end

    ph = phaseLogic(t(k),dist_rem);

    % --------- PROGRESS PRINT ---------
    if mod(k, progressEveryK)==0
        fprintf('[SIM] t=%.1f min | dist=%.2f km | T=%.1fC | SOC=%.2f | pol=(%.2f,%.2f)\n', ...
            t(k)/60, dist(k)/1000, Tpk(k), SOC(k), pol.speedScale, pol.gustScale);
    end

    if t(k) >= nextReplan
        nextReplan = t(k) + MLRisk.replan_every_s;

        SOCm  = SOC(k) + MLRisk.noiseSOC*randn;
        Tm    = Tpk(k) + MLRisk.noiseT*randn;
        Windm = Wind(k) + MLRisk.noiseWind*randn;
        gustm = gust(k);

        bestCost = inf;
        bestPol = pol;

        for ss = MLRisk.actions_speedScale
            for gs = MLRisk.actions_gustScale
                Vg_req = ss*(dist_rem/time_rem);
                Va_cand = computeVa(Route,t(k),ph,Vg_req,Wind(k));

                sigma = densitySigma(Tamb(k));
                if ph=="hover"
                    Pcand = Veh.P_hover0/sqrt(max(sigma,0.3)) + Veh.gust_gain0*gs*abs(gust(k));
                else
                    Va_p = max(Va_cand,0.1);
                    Pcand = (Veh.a3*sigma)*Va_p^3 + Veh.b1/Va_p + Veh.c0 + Veh.gust_gain0*gs*abs(gust(k));
                    if ph=="transition", Pcand = Pcand + Veh.P_trans_extra; end
                    if ph=="approach",   Pcand = Pcand + Veh.P_app_extra; end
                end

                feat = buildThermFeatures(SOCm, Tm, Windm, gustm, Va_cand, dist_rem, time_rem, ss, gs, Pcand);
                pT = predictThermProb(mdlC, feat);

                riskPenalty = MLRisk.wRisk * max(0, pT - MLRisk.p_thresh);
                delayPenalty = MLRisk.wDelay * (1-ss);
                comfortPenalty = MLRisk.wComfort * (1-gs);
                cost = riskPenalty + delayPenalty + comfortPenalty;

                if cost < bestCost
                    bestCost = cost;
                    bestPol.speedScale = ss;
                    bestPol.gustScale  = gs;
                end
            end
        end
        pol = bestPol;

        fprintf('[REPLAN] t=%.1f min -> speedScale=%.2f gustScale=%.2f\n', ...
            t(k)/60, pol.speedScale, pol.gustScale);
    end

    Vg_req = pol.speedScale*(dist_rem/time_rem);
    Va_cmd(k)=computeVa(Route,t(k),ph,Vg_req,Wind(k));

    if ph=="hover"
        Vg(k)=0;
    else
        Vg(k)=Va_cmd(k)-Wind(k);
    end

    if (ph=="cruise"||ph=="approach"||ph=="transition") && Vg(k)<0.5
        failed=true; failCause="HEADWAY"; break
    end

    if ph=="cruise"||ph=="approach"||ph=="transition"
        dist(k+1)=dist(k)+dt*Vg(k);
    else
        dist(k+1)=dist(k);
    end

    sigma=densitySigma(Tamb(k));
    P_hover = Veh.P_hover0/sqrt(max(sigma,0.3));
    Pg = Veh.gust_gain0*pol.gustScale*abs(gust(k));
    Va=max(Va_cmd(k),0.1);

    switch ph
        case "hover"
            Pveh(k)=P_hover+Pg;
        case "transition"
            Pveh(k)=Veh.a3*sigma*Va^3+Veh.b1/Va+Veh.c0+Veh.P_trans_extra+Pg;
        case "cruise"
            Pveh(k)=Veh.a3*sigma*Va^3+Veh.b1/Va+Veh.c0+Pg;
        case "approach"
            Pveh(k)=Veh.a3*sigma*Va^3+Veh.b1/Va+Veh.c0+Veh.P_app_extra+Pg;
    end

    der = thermalDerateAggressive(Tpk(k), Therm.Tmax);
    Pveh(k)=der*Pveh(k);

    Rth_eff = airflowRth(Therm.Rth, Va, ph);
    ThermEff = Therm; ThermEff.Rth = Rth_eff;

    [SOC(k+1),Tpk(k+1),V1(k+1),Vpk(k),Ipk(k),ok,cause] = ...
        battStep(dt,Pveh(k),SOC(k),Tpk(k),V1(k),Tamb(k),Batt,ThermEff,Vmin,Imax);

    featExec = buildThermFeatures(SOC(k), Tpk(k), Wind(k), gust(k), Va_cmd(k), dist_rem, time_rem, pol.speedScale, pol.gustScale, Pveh(k));
    pTherm(k) = predictThermProb(mdlC, featExec);

    if ~ok
        failed=true; failCause=cause; break
    end
end

K=kEnd;
out.t_s=t(1:K);
out.Tamb_C=Tamb(1:K);
out.Wind_ms=Wind(1:K);
out.gust_ms=gust(1:K);
out.SOC=SOC(1:K);
out.Tpk_C=Tpk(1:K);
out.Vpk_V=Vpk(1:K);
out.Ipk_A=Ipk(1:K);
out.Pveh_W=Pveh(1:K);
out.dist_m=dist(1:K);
out.Va_cmd_ms=Va_cmd(1:K);
out.Vg_ms=Vg(1:K);
out.pTherm=pTherm(1:K);
out.failed=failed;
out.failCause=failCause;
end

function feat = buildThermFeatures(SOC, Tpk, Wind, gust, Va, dist_rem, time_rem, speedScale, gustScale, Pveh)
feat = [SOC, Tpk, Wind, gust, Va, dist_rem, time_rem, speedScale, gustScale, Pveh];
end

function p = predictThermProb(mdlC, featRow)
if isstruct(mdlC) && isfield(mdlC,'w')
    z = [1 featRow]*mdlC.w;
    p = 1/(1+exp(-z));
else
    [~,score] = predict(mdlC, featRow);
    if size(score,2)==2
        p = score(2);
    else
        p = max(min(score(1),1),0);
    end
end
p = max(min(p,1),0);
end

function scen = randomScenarioForTraining()
scen.Tamb0C     = -5 + 30*rand;
scen.wind_mean  = -3 + 8*rand;
scen.gust_sigma = 1 + 4*rand;
scen.tau_gust   = 2 + 5*rand;
end

function out = simulateMission_v5Core(tvec, dt, Route, Veh, Batt, Therm, Vmin, Imax, scen, pol)
N = numel(tvec);
[t, Tamb, Wind, gust] = makeWeather(tvec, dt, scen);

SOC=zeros(N,1); Tpk=zeros(N,1); V1=zeros(N,1);
Vpk=zeros(N,1); Ipk=zeros(N,1);
Pveh=zeros(N,1); dist=zeros(N,1);
Va_cmd=zeros(N,1); Vg=zeros(N,1);

SOC(1)=Batt.SOC0; Tpk(1)=Therm.T0; V1(1)=0;
failed=false; kEnd=1;

for k=1:N-1
    kEnd=k;
    dist_rem = max(Route.D_m - dist(k),0);
    time_rem = max(Route.Tsched_s - t(k),1e-3);
    if dist(k)>=Route.D_m, break; end

    ph = phaseLogic(t(k),dist_rem);

    Vg_req = pol.speedScale*(dist_rem/time_rem);
    Va_cmd(k)=computeVa(Route,t(k),ph,Vg_req,Wind(k));

    if ph=="hover", Vg(k)=0; else, Vg(k)=Va_cmd(k)-Wind(k); end
    if (ph=="cruise"||ph=="approach"||ph=="transition") && Vg(k)<0.5
        failed=true; break
    end

    if ph=="cruise"||ph=="approach"||ph=="transition"
        dist(k+1)=dist(k)+dt*Vg(k);
    else
        dist(k+1)=dist(k);
    end

    sigma=densitySigma(Tamb(k));
    P_hover = Veh.P_hover0/sqrt(max(sigma,0.3));
    Pg = Veh.gust_gain0*pol.gustScale*abs(gust(k));
    Va=max(Va_cmd(k),0.1);

    switch ph
        case "hover"
            Pveh(k)=P_hover+Pg;
        case "transition"
            Pveh(k)=Veh.a3*sigma*Va^3+Veh.b1/Va+Veh.c0+Veh.P_trans_extra+Pg;
        case "cruise"
            Pveh(k)=Veh.a3*sigma*Va^3+Veh.b1/Va+Veh.c0+Pg;
        case "approach"
            Pveh(k)=Veh.a3*sigma*Va^3+Veh.b1/Va+Veh.c0+Veh.P_app_extra+Pg;
    end

    der = thermalDerateAggressive(Tpk(k), Therm.Tmax);
    Pveh(k)=der*Pveh(k);

    Rth_eff = airflowRth(Therm.Rth, Va, ph);
    ThermEff = Therm; ThermEff.Rth = Rth_eff;

    [SOC(k+1),Tpk(k+1),V1(k+1),Vpk(k),Ipk(k),ok,~]=...
        battStep(dt,Pveh(k),SOC(k),Tpk(k),V1(k),Tamb(k),Batt,ThermEff,Vmin,Imax);

    if ~ok, failed=true; break; end
end

K=kEnd;
out.t_s=t(1:K); out.Tamb_C=Tamb(1:K); out.Wind_ms=Wind(1:K); out.gust_ms=gust(1:K);
out.SOC=SOC(1:K); out.Tpk_C=Tpk(1:K); out.Vpk_V=Vpk(1:K); out.Ipk_A=Ipk(1:K);
out.Pveh_W=Pveh(1:K); out.dist_m=dist(1:K); out.Va_cmd_ms=Va_cmd(1:K); out.Vg_ms=Vg(1:K);
out.failed=failed;
end

function ph=phaseLogic(t,dist_rem)
if t<=60
    ph="hover";
elseif t<=120
    ph="transition";
elseif dist_rem<=2000
    ph="approach";
else
    ph="cruise";
end
end

function Va=computeVa(Route,t,ph,Vg_req,Wind)
switch ph
    case "hover"
        Va=0;
    case "transition"
        Va=25;
    case "cruise"
        Va=min(max(Vg_req+Wind,Route.Va_min),Route.Va_max);
    case "approach"
        Va=15;
end
end

function [t,Tamb,Wind,gust]=makeWeather(tvec,dt,scen)
t=tvec;
Tamb=scen.Tamb0C*ones(size(t));
gust=zeros(size(t));
a=exp(-dt/scen.tau_gust);
for k=2:numel(t)
    gust(k)=a*gust(k-1)+sqrt(1-a^2)*scen.gust_sigma*randn;
end
Wind=scen.wind_mean+gust;
end

function sigma=densitySigma(TambC)
rho0=1.225;
rho=rho0*(288.15/(TambC+273.15));
sigma=rho/rho0;
end

function scale = thermalDerateAggressive(T, Tmax)
T1 = Tmax - 18;
T2 = Tmax - 6;
if T <= T1
    scale = 1.0;
elseif T <= T2
    scale = 1.0 - 0.20*(T - T1)/(T2 - T1);
elseif T < Tmax
    scale = 0.80 - 0.15*(T - T2)/(Tmax - T2);
else
    scale = 0.60;
end
end

function Rth_eff = airflowRth(Rth_base, Va, ph)
switch ph
    case "hover",      gain = 0.0;
    case "transition", gain = 0.6;
    case "cruise",     gain = 1.0;
    case "approach",   gain = 0.7;
    otherwise,         gain = 0.5;
end
improve = 1 + gain*0.35*tanh(Va/25);
Rth_eff = Rth_base / improve;
end

function [SOCn,Tn,V1n,V,I,ok,cause]=battStep(dt,P,SOC,T,V1,Tamb,Batt,Therm,Vmin,Imax)
cause="OK"; ok=true;

dT=T-25;
R0=Batt.R_age*Batt.R0_25C*(1+Batt.alphaR*dT);
R1=Batt.R_age*Batt.R1_25C*(1+Batt.alphaR*dT);
ocv=Batt.OCV0+(Batt.OCV1-Batt.OCV0)*SOC;

if P<=0
    I=0;
else
    A=-R0; B=(ocv-V1); C=-P;
    disc=B^2-4*A*C;
    s=sqrt(max(disc,0));
    I1=(-B+s)/(2*A);
    I2=(-B-s)/(2*A);
    cand=[I1 I2];
    cand=cand(cand>0 & isfinite(cand));
    if isempty(cand), I=0; else, I=min(cand); end
end

I=min(I,Imax);
V=ocv-I*R0-V1;

dV1=(-(1/(R1*Batt.C1))*V1+(1/Batt.C1)*I);
V1n=V1+dt*dV1;

SOCn=SOC-dt*(I/(Batt.Q_Ah*3600));

Qdot=I^2*(R0+0.5*R1);
Tn=T+dt*((Qdot-(T-Tamb)/Therm.Rth)/Therm.Cth);

if V<Vmin, ok=false; cause="V_MIN"; end
if Tn>Therm.Tmax, ok=false; cause="T_MAX"; end
if SOCn<=0.01, ok=false; cause="SOC_MIN"; end
end

function w = logisticTrain(X, y, w0)
w = w0; lr = 0.05;
for it=1:400
    z = X*w;
    p = 1./(1+exp(-z));
    g = X'*(p - y)/size(X,1);
    w = w - lr*g;
end
end
