import React from 'react';

export default function ConfidenceGauge({ score = 0, label = 'Low' }) {
  // Clamp score to [0, 1]
  const clampedScore = Math.max(0, Math.min(1, score));
  
  // Angle in radians. score=0 -> PI (left), score=1 -> 0 (right)
  const rad = Math.PI * (1 - clampedScore);
  const needleLength = 60;
  
  const cx = 100;
  const cy = 90;
  
  const needleX = cx + needleLength * Math.cos(rad);
  const needleY = cy - needleLength * Math.sin(rad);
  
  // Colors based on label
  const colorMap = {
    Low: 'text-[#059669]',
    Medium: 'text-[#d97706]',
    High: 'text-[#dc2626]',
  };
  
  const textColors = colorMap[label] || 'text-[#2563eb]';

  return (
    <div className="flex flex-col items-center justify-center p-4 bg-surface rounded-xl border border-customBorder w-full">
      <h4 className="text-textSecondary text-xs uppercase tracking-wider mb-2">Confidence Level</h4>
      
      <div className="relative w-48 h-24">
        <svg width="100%" height="100%" viewBox="0 0 200 100" className="overflow-visible">
          <defs>
            <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#059669" />
              <stop offset="50%" stopColor="#d97706" />
              <stop offset="100%" stopColor="#dc2626" />
            </linearGradient>
          </defs>
          
          {/* Background Gray Arc */}
          <path
            d="M 20 90 A 80 80 0 0 1 180 90"
            fill="none"
            stroke="#1e2535"
            strokeWidth="12"
            strokeLinecap="round"
          />
          
          {/* Active Gradient Arc */}
          <path
            d="M 20 90 A 80 80 0 0 1 180 90"
            fill="none"
            stroke="url(#gaugeGrad)"
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray="251.3" // PI * 80
            strokeDashoffset={251.3 - (251.3 * clampedScore)}
            className="transition-all duration-700 ease-out"
          />
          
          {/* Needle Line */}
          <line
            x1={cx}
            y1={cy}
            x2={needleX}
            y2={needleY}
            stroke="#e2e8f0"
            strokeWidth="3.5"
            strokeLinecap="round"
            className="transition-all duration-700 ease-out"
          />
          
          {/* Hub Center */}
          <circle cx={cx} cy={cy} r="8" fill="#161b27" stroke="#e2e8f0" strokeWidth="2" />
        </svg>
        
        {/* Value overlay */}
        <div className="absolute bottom-0 left-0 right-0 text-center">
          <span className={`text-xl font-bold font-mono ${textColors}`}>{label}</span>
          <span className="block text-[10px] text-textSecondary font-mono mt-0.5">
            Uncertainty: {(clampedScore * 100).toFixed(1)}%
          </span>
        </div>
      </div>
    </div>
  );
}
