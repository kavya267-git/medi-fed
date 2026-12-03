import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { formatNumber } from '../../utils/format'
import { AXIS_TICK, GRID_STROKE, HOSPITAL_COLORS, TOOLTIP_STYLE } from './theme'

/** Doses needed (with buffer stock) per region, one stacked segment per disease. */
export function VaccineBarChart({ regions, diseases }) {
  const rows = regions.map((region) => ({ name: region.region_name, ...region.by_disease }))
  const height = Math.max(260, rows.length * 34 + 70)
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, bottom: 8, left: 8 }}>
        <CartesianGrid stroke={GRID_STROKE} horizontal={false} />
        <XAxis
          type="number"
          tick={AXIS_TICK}
          tickLine={false}
          axisLine={{ stroke: GRID_STROKE }}
          tickFormatter={(value) => formatNumber(value)}
        />
        <YAxis type="category" dataKey="name" width={130} tick={AXIS_TICK} tickLine={false} axisLine={false} />
        <Tooltip
          {...TOOLTIP_STYLE}
          formatter={(value, name) => [`${formatNumber(Math.round(value))} doses`, name]}
          cursor={{ fill: 'rgba(128,160,197,0.08)' }}
        />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {diseases.map((disease, index) => (
          <Bar
            key={disease.id}
            dataKey={disease.id}
            name={disease.label}
            stackId="doses"
            fill={HOSPITAL_COLORS[index % HOSPITAL_COLORS.length]}
            maxBarSize={22}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}
