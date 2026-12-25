/** X-ray is labelled experimental where rounds are run: it needs many rounds before it tells the classes apart. */
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ExperimentalModelNote } from '../pages/FederatedLearning'

describe('Experimental model note', () => {
  it('labels the X-ray model experimental and says why', () => {
    render(<ExperimentalModelNote modality="xray" />)
    expect(screen.getByText('X-ray model: experimental')).toBeInTheDocument()
    expect(screen.getByText(/needs about 20 rounds/)).toBeInTheDocument()
    expect(screen.getByText(/"No finding" for every image/)).toBeInTheDocument()
  })

  it('shows nothing for the other models', () => {
    for (const modality of ['ehr', 'ecg', 'diabetes']) {
      const { container, unmount } = render(<ExperimentalModelNote modality={modality} />)
      expect(container).toBeEmptyDOMElement()
      unmount()
    }
  })
})
