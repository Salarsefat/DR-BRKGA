package ralb;

import ch.qos.logback.classic.Level;
import org.cloudsimplus.allocationpolicies.VmAllocationPolicySimple;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerSpaceShared;
import org.cloudsimplus.util.Log;
import org.cloudsimplus.utilizationmodels.UtilizationModelDynamic;
import org.cloudsimplus.utilizationmodels.UtilizationModelFull;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

/**
 * Replays task-to-VM schedules produced by the Python package in CloudSim Plus 8.0.0.
 *
 * <p>Input (whitespace separated, one record per line):
 * <pre>
 *   INST name n m
 *   S  s_0 .. s_{m-1}            VM MIPS (one PE per VM)
 *   H  h_0 .. h_{m-1}            host index of every VM
 *   W  w_0 .. w_{n-1}            cloudlet lengths (integer MI)
 *   SCHED id a_0 .. a_{n-1} o_0 .. o_{n-1}   VM of every cloudlet, submission order
 * </pre>
 * Each host gets one PE per VM placed on it, with that VM's MIPS; RAM, storage and
 * bandwidth follow Table 2 of the reference paper. VMs use CloudletSchedulerSpaceShared,
 * cloudlets use full CPU utilisation and are bound to their VM before submission.
 *
 * <p>Output CSV: id, makespan, mean_rt, first_start, n_finished (times relative to the
 * first cloudlet start). With a third argument, per-cloudlet finish times of the first
 * K schedules are written to that file.
 *
 * <p>Time granularity: in CloudSim Plus 8.0.0, {@code DatacenterSimple.updateHostsProcessing()}
 * never schedules the next processing update less than {@code minTimeBetweenEvents + 0.01} s
 * ahead, so the next cloudlet on a VM can start up to ~0.01 s late. With
 * {@code -Dralb.scale=K} all cloudlet lengths are multiplied by K and all reported times
 * divided by K, which shrinks this artefact by a factor K without changing the schedule.
 */
public final class ReplaySchedules {

    private static final double MIN_TIME_BETWEEN_EVENTS = 1e-6;
    /** Cloudlet lengths are multiplied by this factor and reported times divided by it. */
    private static final long SCALE = Long.getLong("ralb.scale", 1L);

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: ReplaySchedules input.txt output.csv [detail.csv K]");
            System.exit(2);
        }
        Log.setLevel(Level.OFF);
        int kDetail = args.length >= 4 ? Integer.parseInt(args[3]) : 0;
        PrintWriter detail = args.length >= 3 ? new PrintWriter(args[2]) : null;
        if (detail != null) detail.println("id,cloudlet,vm,start,finish");
        int written = 0;
        try (BufferedReader in = new BufferedReader(new FileReader(args[0]));
             PrintWriter out = new PrintWriter(args[1])) {
            out.println("id,makespan,mean_rt,first_start,n_finished");
            double[] s = null; int[] h = null; long[] w = null; int n = 0, m = 0;
            String line;
            while ((line = in.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String[] f = line.split("\\s+");
                switch (f[0]) {
                    case "INST" -> { n = Integer.parseInt(f[2]); m = Integer.parseInt(f[3]); }
                    case "S" -> { s = new double[m]; for (int j = 0; j < m; j++) s[j] = Double.parseDouble(f[1 + j]); }
                    case "H" -> { h = new int[m]; for (int j = 0; j < m; j++) h[j] = Integer.parseInt(f[1 + j]); }
                    case "W" -> { w = new long[n]; for (int i = 0; i < n; i++) w[i] = Long.parseLong(f[1 + i]); }
                    case "SCHED" -> {
                        String id = f[1];
                        int[] a = new int[n], o = new int[n];
                        for (int i = 0; i < n; i++) a[i] = Integer.parseInt(f[2 + i]);
                        for (int k = 0; k < n; k++) o[k] = Integer.parseInt(f[2 + n + k]);
                        double[] start = new double[n], finish = new double[n];
                        int done = simulate(s, h, w, a, o, start, finish);
                        double t0 = Double.MAX_VALUE;
                        for (int i = 0; i < n; i++) t0 = Math.min(t0, start[i]);
                        double ms = 0.0, sum = 0.0;
                        for (int i = 0; i < n; i++) { ms = Math.max(ms, finish[i] - t0); sum += finish[i] - t0; }
                        out.printf("%s,%.9f,%.9f,%.9f,%d%n", id, ms, sum / n, t0, done);
                        if (detail != null && written < kDetail) {
                            for (int i = 0; i < n; i++)
                                detail.printf("%s,%d,%d,%.9f,%.9f%n", id, i, a[i], start[i] - t0, finish[i] - t0);
                            written++;
                        }
                    }
                    default -> throw new IllegalArgumentException("unknown record " + f[0]);
                }
            }
        } finally {
            if (detail != null) detail.close();
        }
    }

    static int simulate(double[] s, int[] host, long[] w, int[] assign, int[] order,
                        double[] start, double[] finish) {
        int m = s.length, n = w.length;
        CloudSimPlus sim = new CloudSimPlus(MIN_TIME_BETWEEN_EVENTS);
        int nh = 0;
        for (int hh : host) nh = Math.max(nh, hh + 1);
        List<Host> hosts = new ArrayList<>();
        for (int hh = 0; hh < nh; hh++) {
            List<Pe> pes = new ArrayList<>();
            double mips = 0.0;
            for (int j = 0; j < m; j++) if (host[j] == hh) { pes.add(new PeSimple(s[j])); mips = s[j]; }
            long ram = mips >= 5000 ? 204800 : (mips >= 2500 ? 102400 : 51200); // Table 2
            hosts.add(new HostSimple(ram, 102400, 1048576, pes));
        }
        VmAllocationPolicySimple policy = new VmAllocationPolicySimple(
                (pol, vm) -> Optional.of(hosts.get(host[(int) vm.getId()])));
        new DatacenterSimple(sim, hosts, policy);
        DatacenterBrokerSimple broker = new DatacenterBrokerSimple(sim);
        List<Vm> vms = new ArrayList<>();
        for (int j = 0; j < m; j++) {
            Vm vm = new VmSimple(j, s[j], 1);
            vm.setRam(1024).setBw(1000).setSize(10000);
            vm.setCloudletScheduler(new CloudletSchedulerSpaceShared());
            vms.add(vm);
        }
        List<Cloudlet> cls = new ArrayList<>();
        for (int k = 0; k < n; k++) {
            int i = order[k];
            CloudletSimple c = new CloudletSimple(i, w[i] * SCALE, 1);
            c.setUtilizationModelCpu(new UtilizationModelFull());
            c.setUtilizationModelRam(new UtilizationModelDynamic(0.01));
            c.setUtilizationModelBw(new UtilizationModelDynamic(0.01));
            c.setSizes(1);
            c.setVm(vms.get(assign[i]));
            cls.add(c);
        }
        broker.submitVmList(vms);
        broker.submitCloudletList(cls);
        sim.start();
        int done = 0;
        for (Cloudlet c : broker.getCloudletFinishedList()) {
            int i = (int) c.getId();
            start[i] = c.getExecStartTime() / SCALE;
            finish[i] = c.getFinishTime() / SCALE;
            done++;
        }
        return done;
    }
}
