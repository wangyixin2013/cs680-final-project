"""Refine the existing CS680 guided-DDPM baseline without retraining any GAN.
Run from the original Toy Example directory in the same CUDA environment.
New outputs are written to guidance_refinement/; original runs stay untouched.
"""
import argparse
import io
import json
import math
import shutil
from pathlib import Path
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parent
TARGETS = [0.0, 0.1, 0.2, 0.3]
OLD_SCALES = [1., 5., 20., 100., 500.]
NEW_SCALES = [7.5, 10., 15.]
OLD_SELECTED = {'0.0': 5., '0.1': 5., '0.2': 5., '0.3': 20.}

# Exact archived CSVs from the original evaluation, retained for comparison.
ORIGINAL_PILOT_CSV = 'target,guidance_scale,gr_mean,gb_mean,gr_std,gb_std,gr_sem,gb_sem,minimum_margin_mean,balanced_mae,balanced_mae_std,balanced_mae_ci_low,balanced_mae_ci_high,minimum_margin_mae,gr_mae,gb_mae,hinge_loss,success_rate,overshoot,channel_imbalance,pixel_std,outside_range\r\n0.0,1.0,-0.046411022543907166,0.09067751467227936,0.037728868424892426,0.08643968403339386,0.02178277261555195,0.04990597441792488,-0.06380532681941986,0.08593857288360596,0.03296187147498131,0.05324626620858908,0.11445827782154083,0.06380532681941986,0.05247798562049866,0.11939916014671326,0.06380532681941986,0.0,0.05403590947389603,0.17187714576721191,0.4467960298061371,0.0\r\n0.0,5.0,-0.005011092871427536,0.10222014039754868,0.022105837240815163,0.07220305502414703,0.012762811034917831,0.04168645292520523,-0.00941905565559864,0.06383195519447327,0.03251378610730171,0.028798209503293037,0.08873306959867477,0.020734086632728577,0.01632612571120262,0.11133778840303421,0.015227430500090122,0.5,0.056218236684799194,0.11604716628789902,0.4517402648925781,0.0\r\n0.0,20.0,0.04793629050254822,0.1333325058221817,0.05056697502732277,0.07876009494066238,0.02919485792517662,0.0454721637070179,0.04793629050254822,0.09360805153846741,0.05727796256542206,0.04227873682975769,0.15044757910072803,0.053883589804172516,0.053883589804172516,0.1333325058221817,0.0029736498836427927,0.75,0.09212122112512589,0.08539621531963348,0.4645322263240814,0.0\r\n0.0,100.0,0.06599196046590805,0.11941758543252945,0.04309484362602234,0.043530795723199844,0.024880819022655487,0.025132516399025917,0.06599196046590805,0.09270477294921875,0.041282035410404205,0.04536430398002267,0.12727923318743706,0.06599196046590805,0.06599196046590805,0.11941758543252945,0.0,1.0,0.09270477294921875,0.0534256212413311,0.43378427624702454,0.0\r\n0.0,500.0,0.07044540345668793,0.11772376298904419,0.04902125522494316,0.04810924828052521,0.02830243483185768,0.02777588739991188,0.07044540345668793,0.09408459067344666,0.046508193016052246,0.04358660243451595,0.137098278850317,0.07044540345668793,0.07044540345668793,0.11772376298904419,0.0,1.0,0.09408458322286606,0.04727836325764656,0.3868963122367859,0.0\r\n0.1,1.0,-0.04665534198284149,0.09406214207410812,0.04141264408826828,0.08983765542507172,0.02390960231423378,0.05186779424548149,-0.0659269392490387,0.11042265594005585,0.016719311475753784,0.09340706840157509,0.1245497316122055,0.16592693328857422,0.14665533602237701,0.07418994605541229,0.18671923875808716,0.0,0.017063021659851074,0.17926067113876343,0.44572967290878296,0.0\r\n0.1,5.0,0.005309614352881908,0.11995308846235275,0.025259288027882576,0.0815802812576294,0.014583457261323929,0.04710039496421814,-0.004704253748059273,0.08736882358789444,0.014745956286787987,0.07373006641864777,0.10100758448243141,0.10470424592494965,0.09469038248062134,0.08004726469516754,0.12473747134208679,0.0,0.025000084191560745,0.1346711963415146,0.442627876996994,0.0\r\n0.1,20.0,0.13055646419525146,0.24691557884216309,0.036372676491737366,0.07019461691379547,0.02099977433681488,0.04052687808871269,0.13055646419525146,0.09307383000850677,0.04732104763388634,0.050785185769200325,0.1373019590973854,0.03923208266496658,0.03923208266496658,0.14691558480262756,0.004337809979915619,0.75,0.09090492874383926,0.11635911464691162,0.43728628754615784,0.0\r\n0.1,100.0,0.22687651216983795,0.3403737545013428,0.07993673533201218,0.14285822212696075,0.04615149274468422,0.08247923105955124,0.22687651216983795,0.18362514674663544,0.10755153745412827,0.08422700501978397,0.30129551887512207,0.12687651813030243,0.12687651813030243,0.24037374556064606,0.0,1.0,0.18362514674663544,0.11349724233150482,0.348304808139801,0.0\r\n0.1,500.0,0.23122552037239075,0.32528480887413025,0.0780859962105751,0.16207513213157654,0.04508296772837639,0.09357412159442902,0.22977863252162933,0.17825517058372498,0.11288988590240479,0.07536027487367392,0.3063708506524563,0.1297786384820938,0.13122554123401642,0.22528479993343353,0.0,1.0,0.17825515568256378,0.09695304930210114,0.3351045548915863,0.0\r\n0.2,1.0,-0.04753025993704796,0.09900715947151184,0.04325423389673233,0.09427618980407715,0.02497284486889839,0.05443038418889046,-0.06792480498552322,0.17426154017448425,0.027997061610221863,0.1543796956539154,0.2066558226943016,0.26792478561401367,0.2475302517414093,0.1009928435087204,0.3485230803489685,0.0,0.0,0.18732652068138123,0.44201570749282837,0.0\r\n0.2,5.0,0.010600741021335125,0.14595620334148407,0.02081502042710781,0.10438355803489685,0.01201755739748478,0.06026587262749672,-0.005254991352558136,0.12971854209899902,0.04325269162654877,0.09503768384456635,0.1748288832604885,0.20525500178337097,0.18939925730228424,0.07003781199455261,0.25144004821777344,0.0,0.003998501226305962,0.16706693172454834,0.4213683009147644,0.0\r\n0.2,20.0,0.24654525518417358,0.43647754192352295,0.06149104982614517,0.17446908354759216,0.0355018749833107,0.10072977095842361,0.24654525518417358,0.1531365066766739,0.10259805619716644,0.06190209649503231,0.26428354531526566,0.06979545205831528,0.06979545205831528,0.2364775538444519,0.011625107377767563,0.75,0.14732395112514496,0.18993228673934937,0.36557072401046753,0.0\r\n0.2,100.0,0.36637961864471436,0.5742404460906982,0.034353774040937424,0.1181613951921463,0.019834160804748535,0.06822051107883453,0.36637961864471436,0.27031004428863525,0.06445090472698212,0.2261824533343315,0.34567661583423615,0.16637960076332092,0.16637960076332092,0.3742404580116272,0.0,1.0,0.27031004428863525,0.20786084234714508,0.3609989583492279,0.0\r\n0.2,500.0,0.3482864201068878,0.5079468488693237,0.03990700840950012,0.16828058660030365,0.023040320724248886,0.0971568375825882,0.3404172658920288,0.22811664640903473,0.10345292091369629,0.11917924135923386,0.33711934834718704,0.14041726291179657,0.14828641712665558,0.3079468905925751,0.0,1.0,0.22811666131019592,0.1753987967967987,0.375703901052475,0.0\r\n0.3,1.0,-0.046347618103027344,0.10618042945861816,0.042529817670583725,0.09865419566631317,0.024554602801799774,0.05695802718400955,-0.06663200259208679,0.27008360624313354,0.03090796433389187,0.24741603434085846,0.3045402690768242,0.36663204431533813,0.3463476300239563,0.1938195824623108,0.5401672124862671,0.0,0.0,0.1930968165397644,0.43934306502342224,0.0\r\n0.3,5.0,0.035607390105724335,0.19327551126480103,0.01955392025411129,0.13506433367729187,0.011289460584521294,0.0779794305562973,0.02033236250281334,0.18555855751037598,0.07185439765453339,0.1252906620502472,0.2587518095970154,0.2796676456928253,0.264392614364624,0.10672449320554733,0.37111711502075195,0.0,0.0,0.18821817636489868,0.4127044081687927,0.0\r\n0.3,20.0,0.32413461804389954,0.5612251162528992,0.07507795840501785,0.1866394579410553,0.04334627836942673,0.1077563464641571,0.32413461804389954,0.16922339797019958,0.09289808571338654,0.08062779530882835,0.27142054960131645,0.07336660474538803,0.07336660474538803,0.26508021354675293,0.02654353529214859,0.75,0.1559516191482544,0.23709046840667725,0.37204858660697937,0.0\r\n0.3,100.0,0.4613184928894043,0.742240846157074,0.07172007858753204,0.10885751992464066,0.04140760749578476,0.06284891813993454,0.4613184928894043,0.3017796277999878,0.07914736866950989,0.22902090102434158,0.3745383620262146,0.16131848096847534,0.16131848096847534,0.44224074482917786,0.0,1.0,0.3017796277999878,0.2809222936630249,0.3992427885532379,0.0\r\n0.3,500.0,0.4961581826210022,0.7375301718711853,0.06245224177837372,0.08496162295341492,0.03605681657791138,0.04905261844396591,0.4961581826210022,0.3168441951274872,0.048920560628175735,0.26836830377578735,0.3653200566768646,0.19615818560123444,0.19615818560123444,0.43753015995025635,0.0,1.0,0.3168441951274872,0.2413720041513443,0.4050256907939911,0.0\r\n'
ORIGINAL_SUMMARY_CSV = 'method,pooled_n,mean_balanced_mae,mean_margin_mae,mean_hinge_loss,mean_success_rate,mean_target_fid,mean_target_kid,pooled_fid,pooled_kid,mean_hellinger,mean_kl,mean_lpips,seconds_per_image,unet_forward_steps,unet_backward_steps_min,unet_backward_steps_max,speedup_vs_standard,speedup_vs_guided\r\nx0,64,0.07882454805076122,0.09918856620788574,0.1032225014641881,0.140625,392.25086956322474,0.22114616530476072,287.29236470679325,0.1384222291217152,0.3817925847638501,1.1644002204837935,0.34701381375392276,0.008477801562548848,0,0,0,1106.6083912461686,2432.6185047833346\r\nx10,64,0.07150129228830338,0.09339439868927002,0.10874387435615063,0.078125,390.0050763323479,0.19869457551154723,279.11966120171246,0.12141639638573754,0.3833164079434309,1.3508063414956226,0.33977735390265784,0.11858262499754346,11,0,0,79.11451065137732,173.91466044342184\r\nx25,64,0.07434828206896782,0.08915666863322258,0.09498257096856833,0.125,371.3191375501045,0.14238009618875525,255.91318337853872,0.07657079953463741,0.42759900800782746,1.4864188732962536,0.3713148405154546,0.2535044078122155,26,0,0,37.00766558420515,81.35265630652925\r\nx50,64,0.07259163819253445,0.0921956654638052,0.09734223317354918,0.109375,372.481064910688,0.12829784984241266,253.98083199725767,0.05192980753208687,0.41088113161696294,1.508660769600413,0.38137266933918,0.48061361094096355,51,0,0,19.520059638071363,42.91026406963466\r\nx100,64,0.07824854366481304,0.08473747782409191,0.08655827725306153,0.125,362.9688793993705,0.09538837858836546,248.98868641811222,0.05735959790893652,0.4806710250656863,1.7616036001076485,0.3731306537985802,0.9426514609394872,101,0,0,9.952359633629932,21.87792393636495\r\nx300,64,0.10106034856289625,0.07353971339762211,0.04822188522666693,0.46875,348.07858760826906,0.07928926107350565,231.71320164388078,0.03657850205316526,0.46052645642711865,1.7844159614897126,0.3787196551760037,2.644235781250245,301,0,0,3.547946221346658,7.799326031049443\r\nx500,64,0.15634644962847233,0.13078731670975685,0.10356626845896244,0.375,326.14033317280655,0.033181379249644705,210.79996765093267,0.009772938190151237,0.4873033986153711,1.8211420649888321,0.45547343840201693,4.562303967189109,501,0,0,2.056330839835855,4.5203601314718265\r\nguided,64,0.1310176681727171,0.13278202153742313,0.15989984385669231,0.140625,322.34481143295034,0.03187965675432847,223.04200389204436,0.017845667115283348,0.42253287556302055,1.8005881999969036,0.44258545786142345,20.623256960937397,1000,1000,1000,0.4549042067509597,1.0\r\nstandard,64,0.2019731719046831,0.2576190382242203,0.35435267724096775,0.03125,316.0191252398617,0.02677153716855596,203.34291481339517,0.00903616685556985,0.34041881756311987,1.0529264291484246,0.45986377994219463,9.381606348436435,1000,0,0,1.0,2.198265008675676\r\n'


def select_strengths(df):
    expected = {(c, s) for c in TARGETS for s in OLD_SCALES + NEW_SCALES}
    actual = set(zip(df.target, df.guidance_scale))
    if actual != expected or len(df) != len(expected):
        raise RuntimeError('Expected one pilot result for each of the 32 target/strength pairs.')
    if not df.balanced_mae.map(math.isfinite).all():
        raise RuntimeError('Non-finite pilot error; do not select a strength.')
    best = (df.sort_values(['balanced_mae', 'guidance_scale'])
              .groupby('target', as_index=False).first())
    return {str(float(r.target)): float(r.guidance_scale) for r in best.itertuples()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'pilot', 'main', 'metrics'], default='all')
    parser.add_argument('--old', default='main_experiment')
    parser.add_argument('--x0', default='x0_baseline')
    parser.add_argument('--out', default='guidance_refinement')
    args = parser.parse_args()
    import torch
    import evaluate_main_experiment as E
    if not torch.cuda.is_available() or E.DEVICE != 'cuda':
        raise RuntimeError('Use the original CUDA-enabled project environment.')
    old, x0, out = [ROOT / p for p in (args.old, args.x0, args.out)]
    old, x0, out = [p.resolve() for p in (old, x0, out)]
    if out in (old, x0) or old in out.parents or x0 in out.parents:
        raise RuntimeError('Output must be separate from the original experiment directories.')
    out.mkdir(parents=True, exist_ok=True)
    assert E.TARGETS == TARGETS and E.N_PILOT == 4 and E.N_IMAGES == 16
    assert E.PILOT_SEED == 81000 and E.TEST_SEED == 91000 and E.N_UNCONDITIONAL == 64
    manifest = E.read_json(old / 'main_manifest.json')
    if (manifest['selected_guidance'] != OLD_SELECTED or manifest['batch_size'] != 4
        or manifest['n_images'] != 16 or manifest['n_unconditional'] != 64):
        raise RuntimeError('Original main manifest differs from the report experiment.')
    old_pilot = pd.read_csv(io.StringIO(ORIGINAL_PILOT_CSV))
    old_summary = pd.read_csv(io.StringIO(ORIGINAL_SUMMARY_CSV))
    old_pilot.to_csv(out / 'original_pilot_results.csv', index=False)
    old_summary.to_csv(out / 'original_method_summary.csv', index=False)
    # Verify local pilot agrees with the archived run, when the full original CSV exists.
    local_pilot_path = old / 'guidance_pilot_results.csv'
    if local_pilot_path.exists():
        local = pd.read_csv(local_pilot_path)
        joined = old_pilot.merge(local, on=['target','guidance_scale'], suffixes=('_archive','_local'))
        if len(joined) and not ((joined.balanced_mae_archive - joined.balanced_mae_local).abs() < 1e-6).all():
            raise RuntimeError('Local pilot differs from the archived original results.')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Use the same GPU/software as the original run for comparable timing.', flush=True)
    E.OUTPUT = out
    if args.phase in ('all', 'pilot'):
        pipe = E.load_diffusion()
        rows = []
        for c in TARGETS:
            for s in NEW_SCALES:
                folder = E.pilot_folder(c, s)
                E.generate_condition(pipe=pipe, method='guided', target=c, folder=folder,
                    n_images=E.N_PILOT, batch_size=4, base_seed=E.PILOT_SEED, guidance_scale=s)
                data = E.read_condition(folder)
                rows.append({'target': c, 'guidance_scale': s,
                             **E.color_metrics(data['final'], c)})
                pd.DataFrame(rows).to_csv(out / 'new_pilot_results.csv', index=False)
        del pipe
        torch.cuda.empty_cache()
        df = pd.concat([old_pilot, pd.DataFrame(rows)], ignore_index=True).sort_values(['target','guidance_scale'])
        selected = select_strengths(df)
        df.to_csv(out / 'guidance_pilot_results.csv', index=False)
        E.write_json(selected, out / 'selected_guidance.json')
        print(df.pivot(index='guidance_scale', columns='target', values='balanced_mae').to_string(), flush=True)
        print('Selected:', selected, flush=True)
    if args.phase == 'pilot':
        return
    selected = E.read_json(out / 'selected_guidance.json')
    df = pd.read_csv(out / 'guidance_pilot_results.csv')
    if selected != select_strengths(df):
        raise RuntimeError('Selection does not agree with complete pilot results.')
    changed = [c for c in TARGETS if selected[str(c)] != OLD_SELECTED[str(c)]]
    print('Targets requiring new held-out samples:', changed, flush=True)
    E.write_json({**manifest, 'selected_guidance': selected}, out / 'main_manifest.json')
    E.write_json({'old': OLD_SELECTED, 'new': selected, 'changed_targets': changed}, out / 'selection_changes.json')
    if args.phase in ('all', 'main') and changed:
        pipe = E.load_diffusion()
        for c in changed:
            s = selected[str(c)]
            E.generate_condition(pipe=pipe, method='guided', target=c,
                folder=E.guided_folder(c, s), n_images=E.N_IMAGES, batch_size=4,
                base_seed=E.TEST_SEED, guidance_scale=s)
        del pipe
        torch.cuda.empty_cache()
    if args.phase == 'main':
        return

    # Reuse raw saved outputs. No GAN weights or training are needed here.
    E.gan_folder = lambda t,c: (x0 if t == 0 else old) / 'main' / f'x{t}' / E.tag(c)
    E.guided_folder = lambda c,s: (out if c in changed else old) / 'main' / 'guided' / E.tag(c) / E.scale_tag(s)
    E.standard_folder = lambda: old / 'main' / 'standard'
    E.TIMESTEPS = [0] + list(E.TIMESTEPS)
    E.METHODS = ['x0'] + list(E.METHODS)
    for t in E.TIMESTEPS:
        for c in TARGETS:
            d = E.read_condition(E.gan_folder(t,c))
            if len(d['final']) != 16 or d['meta']['base_seed'] != E.TEST_SEED:
                raise RuntimeError(f'Wrong or incomplete original GAN condition x{t}, c={c}.')
    for c in TARGETS:
        d = E.read_condition(E.guided_folder(c,selected[str(c)]))
        if len(d['final']) != 16 or d['meta']['base_seed'] != E.TEST_SEED:
            raise RuntimeError(f'Wrong or incomplete guided condition c={c}.')
    d = E.read_condition(E.standard_folder())
    if len(d['final']) != 64 or d['meta']['base_seed'] != E.TEST_SEED:
        raise RuntimeError('Wrong or incomplete standard DDPM condition.')
    original_plot = E.plot_experiment2
    def plot_nine(df, summary, visual, output):
        original_plot(df, summary, visual, output)
        labels = ['GAN only (t=0)', 't=10', 't=25', 't=50', 't=100', 't=300', 't=500', 'Guided DDPM', 'Standard DDPM']
        fig, axes = E.plt.subplots(3,3,figsize=(9,6.3),sharex=True,sharey=True)
        for ax, name, label in zip(axes.flat,E.METHODS,labels):
            d = df[df.method == name].sort_values('target')
            ax.plot(TARGETS,TARGETS,'k--',lw=1,label='Target')
            for channel, legend in [('gr','G−R'),('gb','G−B')]:
                ax.errorbar(d.target,d[f'final_{channel}_mean'],yerr=d[f'final_{channel}_sem'],color=E.COLORS[channel],marker='o',ms=3,lw=1,capsize=2,label=legend)
            ax.set_title(label); ax.set_xticks(TARGETS); ax.grid(alpha=.18)
        handles, legends = axes[0,0].get_legend_handles_labels()
        fig.supxlabel('Requested margin',y=.065); fig.supylabel('Achieved margin')
        fig.legend(handles,legends,loc='lower center',ncol=3,frameon=False)
        fig.tight_layout(rect=(.02,.11,1,1))
        E.save_figure(fig,output/'final_response_report')
        # Keep the report's requested horizontal layout: c=0, 0.3, 0.1.
        fig, axes = E.plt.subplots(6,9,figsize=(11,7.5))
        for i,c in enumerate([0.,.3,.1]):
            for j,name in enumerate(E.METHODS):
                for k in range(2):
                    ax=axes[i*2+k,j]
                    ax.imshow(E.image_01(visual[(name,c)][k]).permute(1,2,0).numpy(), interpolation='nearest')
                    ax.set_xticks([]); ax.set_yticks([])
                    for spine in ax.spines.values(): spine.set_visible(False)
                    if i==0 and k==0: ax.set_title(labels[j],fontsize=9)
                    if j==0: ax.set_ylabel(f'c={c:.1f}\n#{k+1}',rotation=0,ha='right',va='center',fontsize=9)
        fig.tight_layout(pad=.4)
        E.save_figure(fig,output/'visual_examples_report')
    E.plot_experiment2 = plot_nine
    E.run_experiment2()
    result_dir = out/'results'/'experiment2'
    updated = pd.read_csv(result_dir/'method_summary.csv')
    keys = ['mean_balanced_mae','pooled_fid','pooled_kid','mean_lpips','seconds_per_image']
    if not updated[keys].apply(lambda col:col.map(math.isfinite)).all().all():
        raise RuntimeError('Missing or non-finite metrics; check TorchMetrics/LPIPS dependencies.')
    comparison = old_summary[['method']+keys].merge(updated[['method']+keys],on='method',suffixes=('_old','_new'),validate='one_to_one')
    for key in keys:
        comparison[key+'_delta'] = comparison[key+'_new']-comparison[key+'_old']
    comparison.to_csv(out/'old_vs_refined_summary.csv',index=False)
    # Saved non-guided results remain the report reference; recomputed values are provided separately.
    report = old_summary.copy()
    for col in report.columns.intersection(updated.columns):
        if col != 'method':
            report.loc[report.method=='guided',col]=updated.loc[updated.method=='guided',col].iloc[0]
    report['speedup_vs_guided'] = float(report.loc[report.method=='guided','seconds_per_image'].iloc[0])/report.seconds_per_image
    report['speedup_vs_standard'] = float(report.loc[report.method=='standard','seconds_per_image'].iloc[0])/report.seconds_per_image
    report.to_csv(out/'report_method_summary.csv',index=False)
    # Flag drift from old scores rather than silently treating it as a changed GAN result.
    for key,tol in [('mean_balanced_mae',1e-5),('pooled_fid',.1),('pooled_kid',.0001),('mean_lpips',.001),('seconds_per_image',1e-6)]:
        drift = comparison[(comparison.method!='guided') & (comparison[key+'_delta'].abs()>tol)]
        if len(drift): print('WARNING: non-guided recomputation differs for',key,drift.method.tolist(),flush=True)
    print('\nREPORT TABLE\n',report[['method']+keys+['speedup_vs_guided']].to_string(index=False),flush=True)
    delivery = out/'GUIDANCE_REFINEMENT_DELIVERY.zip'
    with zipfile.ZipFile(delivery,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*.csv'))+sorted(out.glob('*.json')):
            z.write(p,p.relative_to(out))
        for p in sorted(result_dir.glob('*')):
            if p.is_file() and p.suffix in ('.csv','.png','.pdf'): z.write(p,p.relative_to(out))
        for folder in [out/'pilot',out/'main'/'guided']:
            for p in sorted(folder.rglob('*.png')): z.write(p,p.relative_to(out))
        z.write(Path(__file__),Path(__file__).name)
    print('Delivery:',delivery,flush=True)

if __name__ == '__main__':
    main()
