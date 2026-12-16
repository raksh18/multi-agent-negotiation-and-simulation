
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import type { AgentResult, ConcessionPoint } from '../types';
import { agentColor } from '../lib/utils';

interface Props {
  points: ConcessionPoint[];
  agents: AgentResult[];
}

/** Round-by-round value of each agent's offers, so you can see who moved and when. */
export default function ConcessionChart({ points, agents }: Props) {
  if (points.length === 0) {
    return (
      <div className="flex min-h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-800/20 px-4 text-center">
        <p className="text-sm font-medium text-slate-300">
          No concession timeline available
        </p>
        <p className="mt-2 max-w-md text-xs leading-5 text-slate-500">
          No numeric offers were made during this negotiation, so there is no
          concession timeline to display.
        </p>
      </div>
    );
  }

  const rounds = Array.from(
    new Set(points.map((p) => p.round)),
  ).sort((a, b) => a - b);

  const data = rounds.map((round) => {
    const row: Record<string, number | undefined> = { round };

    for (const p of points) {
      if (p.round === round) {
        row[p.agent_id] = p.value;
      }
    }

    return row;
  });

  const label =
    points.find((p) => p.label)?.label ?? 'Offer value';

  return (
    <div className="w-full">
      {/* Chart description */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-sm font-semibold text-white">
            Offer movement by round
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Track how each agent's offer changes throughout the negotiation.
          </p>
        </div>

        <span className="rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-1.5 text-xs text-slate-400">
          {rounds.length} rounds recorded
        </span>
      </div>

      {/* Chart */}
      <div className="h-80 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={data}
            margin={{ top: 12, right: 20, bottom: 12, left: 12 }}
          >
            <CartesianGrid
              stroke="#334155"
              strokeDasharray="4 5"
              vertical={false}
            />

            <XAxis
              dataKey="round"
              type="number"
              domain={['dataMin', 'dataMax']}
              allowDecimals={false}
              tick={{ fill: '#94A3B8', fontSize: 11 }}
              tickLine={{ stroke: '#475569' }}
              axisLine={{ stroke: '#475569' }}
              tickMargin={10}
              label={{
                value: 'Negotiation round',
                position: 'insideBottom',
                offset: -5,
                fill: '#94A3B8',
                fontSize: 11,
              }}
            />

            <YAxis
              tick={{ fill: '#94A3B8', fontSize: 11 }}
              tickLine={{ stroke: '#475569' }}
              axisLine={{ stroke: '#475569' }}
              tickMargin={8}
              width={75}
              label={{
                value: label,
                angle: -90,
                position: 'insideLeft',
                fill: '#94A3B8',
                fontSize: 11,
              }}
            />

            <Tooltip
              cursor={{
                stroke: '#64748B',
                strokeDasharray: '4 4',
              }}
              contentStyle={{
                backgroundColor: '#101827',
                border: '1px solid #334155',
                borderRadius: '12px',
                padding: '12px 14px',
                boxShadow: '0 12px 30px rgba(0,0,0,0.3)',
              }}
              labelStyle={{
                color: '#E2E8F0',
                fontWeight: 600,
                fontSize: 12,
                marginBottom: 8,
              }}
              itemStyle={{
                fontSize: 12,
                paddingTop: 3,
                paddingBottom: 3,
              }}
              formatter={(value) => [
                value == null ? '—' : Number(value).toLocaleString(),
                'Offer',
              ]}
              labelFormatter={(value) => `Round ${value}`}
            />

            <Legend
              verticalAlign="top"
              align="right"
              iconType="circle"
              iconSize={8}
              wrapperStyle={{
                paddingBottom: 20,
                fontSize: 11,
                color: '#CBD5E1',
              }}
            />

            {agents.map((agent, index) => (
              <Line
                key={agent.agent_id}
                type="monotone"
                dataKey={agent.agent_id}
                name={agent.name}
                stroke={agentColor(index)}
                strokeWidth={2.5}
                connectNulls
                dot={{
                  r: 4,
                  strokeWidth: 2,
                  fill: '#151F32',
                }}
                activeDot={{
                  r: 7,
                  strokeWidth: 2,
                  fill: agentColor(index),
                }}
                animationDuration={700}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
